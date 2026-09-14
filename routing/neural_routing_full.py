"""
End-to-end router: DistilBERT unfrozen + MLP head, trained jointly.

The frozen router (neural_routing.py) asks "is the routing signal already
exposed by a pretrained embedding?". This one asks the strictly weaker
question "is it learnable from the query text at all?" -- the encoder is
free to build whatever representation the objective wants. If this still
collapses onto 'semantic', the representation was never the bottleneck,
which is a much stronger negative result than the frozen probe alone.

Mean pooling matches what SentenceTransformer did to DistilBERT in the
frozen setup (it wraps a bare MLM checkpoint with a default MEAN pooling
layer), so the two routers differ in what is trained, not in how the
sentence vector is formed.

Nothing here touches neural_routing.py or heads.py: the frozen router keeps
working exactly as before, and `validation_metrics` is imported from
heads.py so the nDCG reported by the two is the same quantity on the same
scale.

Usage:
    python -m routing.neural_routing_full --dev ./data/dev_labeled.parquet
    python -m routing.neural_routing_full --dev ... --trainable-layers 3
    python -m routing.neural_routing_full --dev ... --max-train 3000 --epochs 15
    python -m routing.neural_routing_full --dev ... --select-on f1 \
        --tune-threshold f1 --no-class-weight
    python -m routing.neural_routing_full --dev ... --trainable-layers 2 \
        --reinit-top-layers          # control: same run without the pretrained
                                     # weights in the blocks being trained
    python -m routing.neural_routing_full --dev ... --loss soft-f1 \
        --no-class-weight --batch-size 256 --select-on f1 --tune-threshold f1
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyterrier as pt
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels
# Same nDCG / precision / recall summary the frozen router prints, so the
# two routers are read off the same scale.
from routing.heads import (SELECT_ON, SMOOTH_WINDOW, RBFLayer,
                           validation_metrics)
# The threshold search is shared with the frozen router rather than copied:
# both are the same plug-in rule on the same quantity, P(semantic), and two
# copies would drift. Importing neural_routing costs nothing beyond modules
# this file's dependencies already pull in, and the dependency is one-way --
# neural_routing does not know this module exists.
from routing.neural_routing import (DEFAULT_THRESHOLD, THRESHOLD_CRITERIA,
                                    THRESHOLD_SCORERS, tune_threshold)

MODEL_PATH = "./distilbert-router-base"
CHECKPOINTS_DIR = Path("./artifacts/finetuned")

# Shape of the head on top of the pooled encoder output. "mlp" splits the
# space with hyperplanes, "rbf" with localised units around learned
# prototypes (heads.RBFLayer, the same one the frozen router and the gap
# regressor use, so "rbf" means one thing across all three).
#
# Worth a warning before running the comparison: an RBF's advantage is an
# inductive bias for local decision regions, and that pays when the
# representation is FIXED. Here the encoder is unfrozen and reshapes the
# space to suit whichever head sits on it, so the two are expected to
# converge -- much more so than in neural_routing.py. A difference that
# shows up here and not there would be the surprising result, not the
# expected one.
HEAD_KINDS = ("mlp", "rbf")

# Training objective.
#
#   "ce"      -- softmax cross-entropy, optionally with balanced class
#                weights. The default, and what every result so far used.
#   "soft-f1" -- 1 minus a differentiable macro F1, computed from the
#                predicted probabilities instead of from hard counts.
#
# The reason to want the second one: macro F1 is what --select-on f1 keeps
# and what --tune-threshold f1 optimises, but cross-entropy is not that
# quantity, so the run currently trains on one objective and is judged on
# another, with the threshold search patching the mismatch at the end.
# soft-f1 trains on the metric itself.
#
# MACRO is not a detail here, it is the whole safety property. A binary
# soft F1 on the positive class alone counts hits on 'semantic' and is blind
# to what happens on 'bm25', so predicting 'semantic' for every query scores
# recall 1 and precision equal to the class prior: on a 58/42 split that is
# F1 = 2(0.58)/1.58 = 0.73, a high number for the exact degenerate solution
# this whole thesis is fighting. Averaging the two per-class F1s removes the
# reward -- the bm25 column of a collapsed router is 0.
LOSSES = ("ce", "soft-f1")


class SoftMacroF1Loss(torch.nn.Module):
    """
    1 - macro soft F1 over the batch.

    The counts that make up F1 are not differentiable, so each is replaced
    by its expectation under the predicted distribution: a query with
    P(semantic)=0.7 contributes 0.7 of a true positive to 'semantic' and 0.3
    of a false negative, rather than one or the other. At the corners this
    is exactly F1; in between it is smooth, which is what makes it
    trainable.

    Two things to know before reading any result from it.

    It is a BATCH statistic and does not decompose over examples, unlike
    cross-entropy. The gradient for one query depends on every other query
    in the same batch, so the batch size stops being a pure
    speed/memory knob and becomes part of the objective: with batch 64 and a
    42% minority the soft counts rest on ~27 queries, and the estimate is
    noisy. Prefer a larger --batch-size here than under "ce", and do not
    compare a soft-f1 run against a "ce" run trained at a different one.

    It is also self-balancing -- treating the classes symmetrically is what
    the macro average does -- so stacking balanced class weights on top
    corrects the same skew twice. train() refuses that combination rather
    than silently dropping one of the two.
    """

    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, logits, labels):
        p = torch.softmax(logits.float(), dim=1)
        y = torch.nn.functional.one_hot(labels, num_classes=2).to(p.dtype)
        # Per class, down the batch: (2,) each.
        tp = (p * y).sum(dim=0)
        fp = (p * (1.0 - y)).sum(dim=0)
        fn = ((1.0 - p) * y).sum(dim=0)
        f1 = (2.0 * tp) / (2.0 * tp + fp + fn + self.eps)
        return 1.0 - f1.mean()


def mean_pool(hidden, attention_mask):
    """Masked mean over tokens. Padding must not dilute the vector, and a
    degenerate all-pad row must not divide by zero."""
    mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
    return (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)


class DistilBertRouter(torch.nn.Module):
    """DistilBERT + mean pooling + the same head the frozen router uses, but
    trained end to end: gradients from the cross-entropy reach both the head
    and the six transformer blocks.

    :param head_kind: "mlp" (one hidden ReLU layer) or "rbf" (radial units
        around learned prototypes). Only the head changes -- encoder,
        pooling, loss and schedules are identical -- so the comparison
        isolates its shape. See HEAD_KINDS for why the difference is
        expected to be smaller here than in the frozen router.
    :param n_centers: number of radial units; ignored by head_kind="mlp",
        which uses hidden_dim instead.
    """

    def __init__(self, model_path=MODEL_PATH, hidden_dim=256, dropout=0.1,
                 head_kind="mlp", n_centers=64):
        super().__init__()
        if head_kind not in HEAD_KINDS:
            raise ValueError(f"head_kind must be one of {HEAD_KINDS}, got {head_kind!r}")
        self.encoder = AutoModel.from_pretrained(model_path)
        self.head_kind = head_kind
        # DistilBertConfig exposes hidden_size as an alias of .dim
        dim = self.encoder.config.hidden_size
        if head_kind == "rbf":
            # RBFLayer already applies the dropout to its activations, so the
            # two branches drop out at the same point in the stack.
            self.head = torch.nn.Sequential(
                RBFLayer(dim, n_centers, dropout),
                torch.nn.Linear(n_centers, 2),
            )
        else:
            self.head = torch.nn.Sequential(
                torch.nn.Linear(dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, 2),
            )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(mean_pool(out.last_hidden_state, attention_mask))

    def freeze_encoder_below(self, n_trainable_layers, reinit=False):
        """Partial fine-tuning: keep only the top N transformer blocks
        trainable.

        With labels as noisy as these, a fully unfrozen 66M-parameter
        encoder has ample capacity to memorise the noise; unfreezing 2-3
        blocks gets most of the adaptation at a fraction of that risk.
        Comparing the two is informative in itself: if the fully unfrozen
        run does not beat the partial one, the extra capacity was only
        fitting noise.

        n_trainable_layers=None leaves the whole encoder trainable;
        n_trainable_layers=0 freezes it entirely, which reproduces the
        frozen probe (useful as a sanity check that this file and
        neural_routing.py agree).

        :param reinit: discard the pretrained weights of those top blocks
            and re-initialise them from the model's own scheme, so they are
            learned from this task alone. Ported from neural_routing_reg.py
            unchanged in substance, so "re-initialised top layers" means the
            same thing in the gap regressor and here.

            This is a CONTROL, not a tuning knob: if a router whose top
            blocks start from noise matches one that starts from the
            pretrained weights, the pretrained representation was
            contributing nothing and the model is running on surface
            features -- the standing hypothesis, given that a word count
            matches the gap router's nDCG. It is also a known few-sample
            fine-tuning technique, the topmost blocks being the ones most
            specialised to the masked-language-modelling objective.

            Expect it to be worse: two DistilBERT blocks are ~14M
            parameters against ~2.6k training queries, and the frozen blocks
            below now feed their output through random weights.

            Requires n_trainable_layers > 0. With the whole encoder
            trainable (None) there is no "top" to single out, and with 0
            nothing above the frozen part exists -- in both cases the flag
            would be a silent no-op, which is exactly the failure mode
            _reinit_blocks below refuses to allow.
        """
        if reinit and not n_trainable_layers:
            raise ValueError(
                "reinit needs --trainable-layers N with N > 0: it re-initialises "
                "the trainable top blocks, and with the whole encoder trainable "
                "(default) or fully frozen (0) there are none to re-initialise. "
                "Refusing rather than silently ignoring the flag, because the run "
                "would then look like a control and be a duplicate")
        if n_trainable_layers is None:
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        if n_trainable_layers > 0:
            blocks = list(self.encoder.transformer.layer[-n_trainable_layers:])
            for block in blocks:
                for p in block.parameters():
                    p.requires_grad = True
            if reinit:
                self._reinit_blocks(blocks)

    @staticmethod
    def _reinit_one(module, std):
        """
        The model's own initialisation scheme, written out explicitly:
        normal(0, initializer_range) for Linear weights with zero bias, and
        ones/zeros for LayerNorm.

        Spelled out rather than delegated to the encoder's _init_weights,
        which silently did nothing on this version of transformers -- and a
        no-op here is invisible: the run trains normally, reports normal
        numbers, and looks like a control that it is not.
        """
        if isinstance(module, torch.nn.Linear):
            module.weight.data.normal_(mean=0.0, std=std)
            if module.bias is not None:
                module.bias.data.zero_()
        elif isinstance(module, torch.nn.LayerNorm):
            module.weight.data.fill_(1.0)
            module.bias.data.zero_()

    def _reinit_blocks(self, blocks):
        std = getattr(self.encoder.config, "initializer_range", 0.02)
        # Snapshot one real weight so the change can be asserted: silence is
        # the failure mode that matters here.
        probe = next(m for m in blocks[0].modules()
                     if isinstance(m, torch.nn.Linear)).weight
        before = probe.detach().clone()
        for block in blocks:
            block.apply(lambda m: self._reinit_one(m, std))
        if torch.allclose(before, probe.detach()):
            raise RuntimeError(
                "re-initialisation left the weights unchanged -- refusing to "
                "run, because the result would look like a control but be a "
                "duplicate of the pretrained run")


class QueryDataset(Dataset):
    """Holds raw strings; tokenisation happens in the collate function so
    each batch is padded to its own longest query rather than to a global
    maximum."""

    def __init__(self, queries, labels):
        self.queries = [str(q) for q in queries]
        self.labels = np.asarray(labels).astype(np.int64)

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, i):
        return self.queries[i], self.labels[i]


def make_collate(tokenizer, max_length=32):
    """Dynamic padding: MS MARCO queries are short and highly variable in
    length, so padding per batch instead of to max_length is a large free
    speedup.

    return_token_type_ids=False because the tokenizer saved with this
    checkpoint emits them, and DistilBERT has no segment embeddings to feed
    them to -- passing them through reaches forward() as an unexpected
    keyword argument.
    """
    def collate(rows):
        texts, labels = zip(*rows)
        enc = tokenizer(list(texts), padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt",
                        return_token_type_ids=False)
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc
    return collate


@torch.no_grad()
def evaluate(model, loader, loss_fn, device, eval_ndcg=None):
    """Validation pass. Returns (loss over the whole eval set, validation_metrics dict).

    The loss is computed ONCE over the concatenated logits, not as a
    size-weighted mean of per-batch losses. For cross-entropy the two agree
    exactly, being a mean of per-example terms either way; for SoftMacroF1Loss
    they do not, because F1 is a ratio of sums and the mean of per-batch
    ratios is not the ratio over the set. Averaging batches there would make
    the number that --select-on loss compares depend on how the dev set
    happened to be cut into batches -- and it would sit on ~64 queries at a
    time rather than on all of them, which is exactly the noise this file
    spent the select_on smoothing window trying to get rid of.

    The dev set is a few hundred queries of two floats, so holding the
    logits costs nothing.
    """
    model.eval()
    all_logits, y_true = [], []
    for batch in loader:
        labels = batch.pop("labels").to(device)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(**batch)
        # Kept on `device`: CrossEntropyLoss carries its class-weight tensor
        # there, and a cpu/cuda mix would fail inside the loss rather than here.
        all_logits.append(logits.float())
        y_true.append(labels)
    if not all_logits:
        return 0.0, validation_metrics(np.array([]), np.array([]), eval_ndcg)
    all_logits = torch.cat(all_logits)
    y_true_t = torch.cat(y_true)
    loss = loss_fn(all_logits, y_true_t).item()
    preds = all_logits.argmax(dim=1).cpu().numpy()
    return loss, validation_metrics(preds, y_true_t.cpu().numpy(), eval_ndcg)


@torch.no_grad()
def dev_probabilities(model, loader, device):
    """
    P(semantic) per query and the true labels, in the loader's order.

    evaluate() throws the probabilities away -- it argmaxes to predictions
    on the spot -- and the threshold search needs the continuous scores, so
    this is a second pass rather than a change to that function. It runs
    once per training run, on the dev set, against the restored checkpoint.

    The order matters and is safe: val_loader is built with shuffle=False,
    so the scores line up with y_val row by row.
    """
    model.eval()
    probs, y_true = [], []
    for batch in loader:
        labels = batch.pop("labels")
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            logits = model(**batch)
        probs.append(torch.softmax(logits.float(), dim=1)[:, 1].cpu().numpy())
        y_true.append(labels.numpy())
    return np.concatenate(probs), np.concatenate(y_true)


def train(train_df, eval_df, model_path=MODEL_PATH, epochs=3, batch_size=64,
          encoder_lr=2e-5, head_lr=1e-3, hidden_dim=256, dropout=0.1,
          max_length=32, eval_every=500, warmup_ratio=0.06,
          class_weight=True, trainable_layers=None, out_path=None, seed=42,
          select_on="loss", threshold_criterion="none",
          head_kind="mlp", n_centers=64, reinit_top=False, loss_kind="ce",
          verbose=True):
    """
    Fits the whole network, saves a torch checkpoint, and writes the
    per-validation history next to it as <checkpoint stem>_history.csv so
    the curves can be plotted after the run instead of being scrolled past
    in the terminal. The same rows are returned as a DataFrame.

    :param eval_df: labelled queries used to pick the checkpoint. Not
        optional here: with the encoder unfrozen there is far more to
        overfit than in the frozen setup, and with noisy labels a held-out
        set is the only guard. If it carries ndcg_bm25 / ndcg_semantic the
        router's own nDCG@10 is reported alongside the loss.
    :param select_on: which checkpoint to keep -- "loss" the lowest
        validation cross-entropy, "ndcg" the highest mean nDCG@10 of the
        router, "f1" the highest macro F1. The two maximised criteria are
        averaged over the last SMOOTH_WINDOW validations, because the
        maximum over many evaluations of a noisy statistic mostly picks the
        lucky one; the loss needs no such damping, being an average over
        every validation query.
    :param head_kind: "mlp" or "rbf" -- see DistilBertRouter. Stored in the
        checkpoint, so FineTunedRouter rebuilds the right shape.
    :param n_centers: radial units, for head_kind="rbf".
    :param loss_kind: "ce" or "soft-f1" -- see LOSSES. "soft-f1" requires
        class_weight=False (both correct the same class skew) and adds
        "_softf1" to the default checkpoint name.
    :param reinit_top: re-initialise the trainable top blocks instead of
        starting them from the pretrained weights -- see
        DistilBertRouter.freeze_encoder_below. Requires trainable_layers > 0,
        and adds "_reinit" to the default checkpoint name so a control run
        cannot overwrite the run it is meant to be compared against.
    :param threshold_criterion: "f1" replaces the 0.5 of argmax with the
        threshold on P(semantic) that maximises macro F1 on eval_df,
        "accuracy" with the one that maximises the fraction of correct
        decisions, both measured on the RESTORED checkpoint; "none" keeps
        0.5. Accuracy on classes at roughly 58/42 rewards answering with
        the majority, so expect it to divert fewer queries. The chosen
        value is written into the checkpoint, so FineTunedRouter reloads
        the decision rule along with the weights.

        Note how this interacts with class_weight. Balanced weights already
        move the operating point towards the minority class, and they do it
        by distorting the posterior: the network estimates P(semantic | q)
        under the REWEIGHTED prior, not the true one. So 0.5 was never the
        natural cut here to begin with -- which makes tuning more useful in
        this file than in the frozen one, and at the same time weakens the
        consistency argument behind it, since the plug-in rule assumes a
        calibrated posterior. Running --no-class-weight together with
        --tune-threshold f1 is the cleaner pairing: one mechanism moving
        the operating point, chosen on data, instead of two.

    There is no early stopping: the run always completes `epochs` epochs.
    The validations decide which state is kept, never when to stop, so the
    training curve is always complete and two configurations are directly
    comparable over the same step grid.
    """
    if select_on not in SELECT_ON:
        raise ValueError(f"select_on must be one of {SELECT_ON}, got {select_on!r}")
    if loss_kind not in LOSSES:
        raise ValueError(f"loss_kind must be one of {LOSSES}, got {loss_kind!r}")
    if loss_kind == "soft-f1" and class_weight:
        # Refused rather than resolved silently: dropping the weights would
        # make --no-class-weight a no-op that nothing in the output mentions,
        # and keeping them would double-correct the skew. Either way the run
        # would not be the configuration its command line describes.
        raise ValueError(
            "loss 'soft-f1' already treats the two classes symmetrically, so "
            "balanced class weights correct the same skew a second time. Pass "
            "--no-class-weight with --loss soft-f1")
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = DistilBertRouter(model_path, hidden_dim, dropout,
                             head_kind=head_kind, n_centers=n_centers).to(device)
    model.freeze_encoder_below(trainable_layers, reinit=reinit_top)
    if reinit_top:
        print(f"top {trainable_layers} encoder block(s) re-initialised: "
              f"pretrained weights discarded above the frozen part")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"training {trainable / 1e6:.1f}M parameters on {device}")

    y_train = encode_labels(train_df["label"]).to_numpy()
    y_val = encode_labels(eval_df["label"]).to_numpy()
    collate = make_collate(tokenizer, max_length)
    train_loader = DataLoader(QueryDataset(train_df["query"], y_train),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=4,
                              drop_last=len(train_df) > batch_size)
    val_loader = DataLoader(QueryDataset(eval_df["query"], y_val),
                            batch_size=256, shuffle=False, collate_fn=collate)

    # Both columns, not their difference: every reported figure scores each
    # query with the system the router chose for it.
    eval_ndcg = None
    if {"ndcg_bm25", "ndcg_semantic"} <= set(eval_df.columns):
        eval_ndcg = (eval_df["ndcg_bm25"].to_numpy(),
                     eval_df["ndcg_semantic"].to_numpy())
    elif select_on == "ndcg":
        raise ValueError("--select-on ndcg needs ndcg_bm25 / ndcg_semantic in "
                         "the dev parquet")
    else:
        print("the eval set has no ndcg_bm25 / ndcg_semantic columns, "
              "so the router's nDCG cannot be reported")

    # Unweighted cross-entropy on a skewed set rewards exactly the collapse
    # onto the majority class the frozen router already shows, and an
    # unfrozen encoder collapses faster, not slower. Same formula as
    # sklearn's class_weight="balanced".
    weight = None
    if class_weight:
        counts = np.bincount(y_train, minlength=2)
        weight = torch.tensor(counts.sum() / (2 * np.maximum(counts, 1)),
                              dtype=torch.float32, device=device)
        print(f"class weights: bm25={weight[0]:.3f} semantic={weight[1]:.3f}")
    if loss_kind == "soft-f1":
        loss_fn = SoftMacroF1Loss()
        print(f"loss: soft macro F1 over batches of {batch_size} "
              f"(a batch statistic -- see SoftMacroF1Loss)")
    else:
        loss_fn = torch.nn.CrossEntropyLoss(weight=weight)

    # Two learning rates: the pretrained encoder needs small steps not to
    # wash out its pretraining, the randomly-initialised head needs large
    # ones. A single lr helps neither.
    param_groups = []
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": encoder_lr})
    param_groups.append({"params": model.head.parameters(), "lr": head_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps)

    select_key = select_on if select_on != "loss" else None
    seen = []
    best_score, best_state, step = -float("inf"), None, 0
    # The criterion and the head shape are part of the default name: without
    # them a run kept on macro F1 would overwrite one kept on the loss, and an
    # rbf run would overwrite an mlp one, and in each case the two are
    # different systems. The defaults ("loss", "mlp") add no suffix, so
    # checkpoints written before these flags existed keep their name.
    #
    # --rbf-centers is deliberately NOT in here: sweeping it would still
    # overwrite, so give those runs their own --out.
    #
    # "_reinit" is in here for the same reason but more urgently: the control
    # and the run it is compared against differ in nothing else, so without it
    # they land on the same file and the comparison quietly becomes a run
    # against itself.
    suffix = ("" if head_kind == "mlp" else f"_{head_kind}") + \
             ("" if loss_kind == "ce" else "_softf1") + \
             ("" if select_on == "loss" else f"_{select_on}") + \
             ("_reinit" if reinit_top else "")
    out_path = Path(out_path
                    or CHECKPOINTS_DIR / f"router_distilbert_e2e{suffix}.pt")
    # One row per validation. Kept in memory and dumped at the end, so a run
    # that is killed halfway loses the curves -- acceptable, since the rows
    # are also printed as they are produced.
    history = []
    for epoch in range(epochs):
        for batch in train_loader:
            model.train()
            labels = batch.pop("labels").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                logits = model(**batch)
            loss = loss_fn(logits.float(), labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            # One epoch is thousands of steps on the full training set, so
            # per-epoch validation would leave only a handful of checkpoints
            # to choose from.
            if step % eval_every == 0:
                val_loss, stats = evaluate(model, val_loader, loss_fn,
                                           device, eval_ndcg)
                history.append({"step": step, "epoch": epoch + 1,
                                "val_loss": val_loss, **stats})
                if verbose:
                    print(f"  step {step:6d}  val_loss {val_loss:.4f}  "
                          f"acc {stats['accuracy']:.3f}  routed {stats['routed']:>5}  "
                          f"P(bm25) {stats['precision_bm25']:.3f}  "
                          f"R(bm25) {stats['recall_bm25']:.3f}  "
                          f"f1 {stats['f1']:.3f}  "
                          f"ndcg {stats['ndcg']:.4f}", flush=True)
                # Checkpoint selection only: training always runs to the end
                # of the requested epochs. Two configurations then produce
                # curves of the same length over the same step grid, which
                # is what makes them comparable -- a run truncated early
                # would have to be compared against a longer one.
                if select_key is not None:
                    seen.append(stats[select_key])
                score = (float(np.mean(seen[-SMOOTH_WINDOW:])) if select_key
                         else -val_loss)
                if score > best_score + 1e-4:
                    best_score = score
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}

    # A run shorter than eval_every steps never validated; keep its final
    # state rather than saving nothing.
    if best_state is None:
        val_loss, stats = evaluate(model, val_loader, loss_fn, device, eval_ndcg)
        history.append({"step": step, "epoch": epochs, "val_loss": val_loss,
                        **stats})
        print(f"  final  val_loss {val_loss:.4f}  acc {stats['accuracy']:.3f}  "
              f"routed {stats['routed']}  f1 {stats['f1']:.3f}  "
              f"ndcg {stats['ndcg']:.4f}", flush=True)
    else:
        model.load_state_dict(best_state)

    # After the restore, never before: the threshold belongs to the weights
    # that get saved, and the last-step model is not the one being kept.
    threshold = DEFAULT_THRESHOLD
    if threshold_criterion != "none":
        p_dev, y_dev_ordered = dev_probabilities(model, val_loader, device)
        threshold, tuned, base = tune_threshold(p_dev, y_dev_ordered,
                                                threshold_criterion)
        pred_dev = (p_dev >= threshold).astype(int)
        n_bm25 = int((pred_dev == 0).sum())
        print(f"threshold tuned on {len(y_dev_ordered)} dev queries "
              f"({threshold_criterion}): "
              f"{DEFAULT_THRESHOLD:.2f} -> {threshold:.4f}   "
              f"{threshold_criterion} {base:.4f} -> {tuned:.4f}   "
              f"({n_bm25}/{len(y_dev_ordered)} dev queries sent to bm25)", flush=True)
        # The other criterion at the same point, so the cost of the one that
        # was optimised is visible rather than inferred.
        other = "accuracy" if threshold_criterion == "f1" else "f1"
        print(f"  at that threshold: {other} "
              f"{THRESHOLD_SCORERS[other](pred_dev, y_dev_ordered):.4f}", flush=True)
        if n_bm25 in (0, len(y_dev_ordered)):
            print("  WARNING: the tuned threshold is degenerate -- every dev query "
                  "goes to one system, so the router is not routing. Read this as "
                  "a result about the model, not as an operating point to report",
                  flush=True)
        # Chosen on the same split the checkpoint was selected on, so this
        # is optimistic by exactly as much as any other dev figure here.
        print("  (dev figures -- the threshold is a fitted parameter, so read "
              "it on test)", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # "threshold" is read back with .get, so checkpoints written before this
    # existed still load and keep the 0.5 they were evaluated at.
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_path": model_path, "hidden_dim": hidden_dim,
                "dropout": dropout, "max_length": max_length,
                "threshold": float(threshold),
                # Read back with .get, like "threshold": a checkpoint written
                # before the rbf head existed is an mlp one and carries neither.
                "head_kind": head_kind, "n_centers": n_centers,
                # Recorded, not read back: inference does not depend on it,
                # but a checkpoint that cannot say what it was trained on is
                # one more thing to reconstruct from a file name later.
                "loss_kind": loss_kind}, out_path)
    print(f"checkpoint saved to {out_path}")

    # with_name rather than with_suffix: the checkpoint stem may itself
    # contain dots, and with_suffix would eat the last one.
    history_df = pd.DataFrame(history)
    history_path = out_path.with_name(out_path.stem + "_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"history saved to {history_path}")
    return model, history_df


class FineTunedRouter:
    """
    Inference wrapper exposing the same outer API as NeuralRouter
    (predict_proba / predict / route_batch / transformer), so evaluator.py
    and the confidence-gated variants take it without changes.

    The joblib artifact is gone: there is no sklearn-shaped estimator to
    pickle any more, so the weights are a torch checkpoint. Anything that
    does joblib.load on a router path needs the branch for this.
    """

    def __init__(self, checkpoint=None, batch_size=256):
        self.checkpoint = Path(checkpoint
                               or CHECKPOINTS_DIR / "router_distilbert_e2e.pt")
        self.batch_size = batch_size
        # Stated rather than inferred, exactly as TorchMLPHead does, so a
        # single-class batch still yields a two-column predict_proba.
        self.classes_ = np.array([0, 1])
        self._model = None
        self._tokenizer = None
        self.max_length = 32
        # Overwritten by _load() with whatever the checkpoint carries; the
        # default is what argmax did, so a checkpoint trained without
        # --tune-threshold behaves exactly as it did before.
        self.threshold = DEFAULT_THRESHOLD

    @property
    def device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._model is None:
            ckpt = torch.load(self.checkpoint, map_location="cpu")
            # .get for the two head fields: checkpoints written before the
            # rbf head existed are mlp ones and carry neither.
            self._model = DistilBertRouter(ckpt["model_path"], ckpt["hidden_dim"],
                                           ckpt["dropout"],
                                           head_kind=ckpt.get("head_kind", "mlp"),
                                           n_centers=ckpt.get("n_centers", 64))
            self._model.load_state_dict(ckpt["state_dict"])
            self._model.to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(ckpt["model_path"])
            self.max_length = ckpt["max_length"]
            self.threshold = float(ckpt.get("threshold", DEFAULT_THRESHOLD))
        return self._model, self._tokenizer

    @torch.no_grad()
    def predict_proba(self, queries):
        """(n, 2), the shape sklearn's classifiers return. Column 1 is
        P(semantic)."""
        model, tokenizer = self._load()
        queries = [str(q) for q in queries]
        out = []
        for start in range(0, len(queries), self.batch_size):
            enc = tokenizer(queries[start:start + self.batch_size], padding=True,
                            truncation=True, max_length=self.max_length,
                            return_tensors="pt",
                            return_token_type_ids=False).to(self.device)
            out.append(torch.softmax(model(**enc).float(), dim=1).cpu().numpy())
        return np.vstack(out)

    def predict(self, queries):
        """
        The router's actual decisions, 0 = bm25 and 1 = semantic.

        Thresholded rather than argmaxed. At threshold 0.5 the two agree on
        every input except an exact 0.50/0.50 tie, which argmax resolves to
        bm25 and ">=" to semantic; that needs bitwise-equal logits, so it is
        a convention worth stating rather than a difference worth seeing.

        predict_proba() runs first and loads the checkpoint, which is what
        puts the tuned value in self.threshold -- so the read below is never
        against the default by accident.
        """
        p = self.predict_proba(queries)[:, 1]
        return self.classes_[(p >= self.threshold).astype(int)]

    def route_batch(self, queries):
        return [ID2LABEL[int(p)] for p in self.predict(queries)]

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(route=self.route_batch(df["query"].tolist()))
        )


def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune DistilBERT end-to-end as a query router")
    parser.add_argument("--dev", required=True,
                        help="labelled queries parquet to validate on. Required: "
                             "with the encoder unfrozen there is far more to overfit "
                             "than in the frozen setup")
    parser.add_argument("--train", default="./labeled_queries.parquet")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--head", default="mlp", choices=HEAD_KINDS,
                        help="shape of the head on top of the pooled encoder "
                             "output: 'mlp' splits the space with hyperplanes, "
                             "'rbf' with localised units around learned prototypes. "
                             "With the encoder unfrozen it reshapes the space to "
                             "suit either head, so expect the two to differ less "
                             "here than in the frozen router")
    parser.add_argument("--rbf-centers", type=int, default=64,
                        help="number of radial units; ignored by --head mlp. Not "
                             "part of the default checkpoint name, so give each "
                             "value its own --out when sweeping it")
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=500,
                        help="validation interval in optimiser steps. On a small "
                             "training set lower it, or it never fires. Validations "
                             "only select the checkpoint; they never stop the run")
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--trainable-layers", type=int, default=None,
                        help="unfreeze only the top N transformer blocks "
                             "(default: the whole encoder; 0 freezes it entirely)")
    parser.add_argument("--max-train", type=int, default=None,
                        help="subsample the training set to N queries. Useful as a "
                             "smoke test; as a real run it makes a collapse "
                             "uninterpretable, since too little data and no signal "
                             "look identical")
    parser.add_argument("--no-class-weight", action="store_true",
                        help="disable the balanced class weights")
    parser.add_argument("--loss", default="ce", choices=LOSSES,
                        help="training objective: 'ce' softmax cross-entropy, "
                             "'soft-f1' one minus a differentiable MACRO F1, so "
                             "the run trains on the same quantity --select-on f1 "
                             "and --tune-threshold f1 are judged by. soft-f1 is a "
                             "batch statistic, so raise --batch-size with it and "
                             "do not compare two runs trained at different ones; "
                             "it also requires --no-class-weight")
    parser.add_argument("--select-on", default="loss", choices=SELECT_ON,
                        help="which checkpoint to keep: 'loss' the lowest validation "
                             "cross-entropy, 'ndcg' the highest mean nDCG@10 of the "
                             "router on --dev, 'f1' the highest macro F1, 'accuracy' "
                             "the highest fraction of correct decisions -- which on "
                             "classes at 58/42 rewards answering with the majority, "
                             "so read it against 'f1' rather than instead of it. The "
                             "maximised criteria are averaged over the last few "
                             "validations")
    parser.add_argument("--tune-threshold", default="none", choices=THRESHOLD_CRITERIA,
                        help="how the decision threshold on P(semantic) is chosen on "
                             "--dev, instead of the 0.5 that argmax implies: 'f1' "
                             "maximises macro F1, 'accuracy' the fraction of correct "
                             "decisions, 'none' keeps 0.5. Measured on the restored "
                             "checkpoint and stored inside it, so the evaluator picks "
                             "it up with no flag of its own. Pairs best with "
                             "--no-class-weight: the balanced weights move the "
                             "operating point too, and by distorting the posterior "
                             "the threshold search assumes")
    parser.add_argument("--reinit-top-layers", action="store_true",
                        help="discard the pretrained weights of the trainable "
                             "encoder blocks and learn them from scratch. A "
                             "control: if the result is unchanged, the pretrained "
                             "representation was not being used. Requires "
                             "--trainable-layers N with N > 0, and writes to "
                             "..._reinit.pt so it cannot overwrite the run it is "
                             "compared against")
    parser.add_argument("--seed", type=int, default=42,
                        help="fine-tuning on small sets is seed-sensitive; report "
                             "several seeds rather than one")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    if args.max_train and args.max_train < len(train_df):
        train_df = train_df.sample(n=args.max_train, random_state=args.seed)
        print(f"subsampled the training set to {len(train_df)} queries")
    eval_df = pd.read_parquet(args.dev)
    print(f"train {len(train_df)} / dev {len(eval_df)} queries")

    train(train_df, eval_df, model_path=args.model_path, epochs=args.epochs,
          batch_size=args.batch_size, encoder_lr=args.encoder_lr,
          head_lr=args.head_lr, hidden_dim=args.hidden_dim, dropout=args.dropout,
          max_length=args.max_length,
          eval_every=args.eval_every, warmup_ratio=args.warmup_ratio,
          class_weight=not args.no_class_weight,
          trainable_layers=args.trainable_layers, out_path=args.out,
          select_on=args.select_on, threshold_criterion=args.tune_threshold,
          head_kind=args.head, n_centers=args.rbf_centers,
          reinit_top=args.reinit_top_layers, loss_kind=args.loss,
          seed=args.seed)


if __name__ == "__main__":
    main()
