"""
End-to-end router as a REGRESSION on the nDCG gap.

Why this exists. The router's nDCG is the mean, over the queries, of the
nDCG@10 of the system it picked for each:

    mean_i [ ndcg_bm25_i if diverted else ndcg_semantic_i ]

so the optimal policy is "divert iff E[gap | query] > 0" -- a sign test on
an estimated magnitude. The binary formulation (neural_routing.py,
neural_routing_full.py) estimates P(gap > 0) instead, which is a function
of the sign alone and discards the magnitude that decides what a decision
is worth. That is the measured failure mode of the classifiers: they
predict the label well above chance and win essentially no nDCG, because
the queries they get right have small gaps and the ones they get wrong have
large ones.

This file keeps the same encoder and the same pooling as
neural_routing_full.py and changes exactly two things: the head emits one
scalar instead of two logits, and the loss is Huber on the gap instead of
cross-entropy on the label. Everything else -- mean pooling, two learning
rates, no early stopping, the history CSV -- is deliberately identical, so
the comparison isolates the target.

Three consequences worth knowing before reading any output.

Near-ties stop being a problem. The classification pipeline drops them
(|gap| <= epsilon) and then meets them anyway at inference; here they are
simply examples whose target is near zero, which is what they are. Train on
a labelled set generated WITHOUT the epsilon filter: that is most of the
point, and the script warns if the file it is given looks filtered.

The target is noisy and coarse. With roughly one judged passage per query,
nDCG@10 takes few discrete values and the gap is a difference of two of
them. Hence Huber rather than MSE: MSE is dominated by the large-|gap|
outliers, which matter most but are also where the qrel noise bites
hardest.

Expect a terrible R^2, and do not read it as failure. Routing does not need
an accurate gap, it needs the right SIGN where the gap is large; a model
that explains little variance can still come out ahead if its errors sit on
the near-ties, where they cost nothing. Judge this on the router's own mean
nDCG@10, exactly as the classifiers had to be judged on it rather than on
accuracy.

Usage:
    python -m routing.neural_routing_reg --dev ./labeled_queries_dev.parquet
    python -m routing.neural_routing_reg --dev ... --trainable-layers 3
    python -m routing.neural_routing_reg --dev ... --max-train 3000 --eval-every 20
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyterrier as pt
import torch
from scipy.stats import spearmanr
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels
# Same nDCG / precision / recall summary the other two routers print, so all
# three are read off the same scale.
from routing.heads import (SELECT_ON, SMOOTH_WINDOW, router_ndcg,
                           validation_metrics)
# Shared with the classification router on purpose: the sentence vector must
# be formed identically or the comparison measures pooling, not the target.
from routing.neural_routing_full import MODEL_PATH, mean_pool

CHECKPOINTS_DIR = Path("./artifacts/finetuned")

# Grid used only to REPORT what the best achievable threshold would have
# been on the validation set. It is never used to select the checkpoint --
# that stays on the loss -- and the threshold actually shipped must be tuned
# on a split that is not the one you report on.
THRESHOLD_GRID = np.linspace(-0.20, 0.40, 61)

HEAD_KINDS = ("mlp", "rbf")


class RBFHead(torch.nn.Module):
    """
    Radial basis head: k localized units instead of hyperplanes.

        phi_j(x) = exp(-gamma_j * ||x - c_j||^2),   out = w . phi + b

    An MLP splits the space with hyperplanes and is global -- every unit
    answers about a whole half-space. An RBF is local: each unit answers
    "is this query near this prototype?". If the routing signal lives in a
    few pockets of the embedding space rather than along a few directions,
    this is the better shape, which is the only reason to try it.

    Both the input and the centres are L2-normalised, so

        ||x_hat - c_hat||^2 = 2 - 2 cos(x, c)

    and the units respond to DIRECTION, not magnitude. That normalisation
    is not cosmetic: in 768 dimensions raw Euclidean distances concentrate
    -- everything is roughly equidistant from everything -- so unnormalised
    units would all fire almost identically and the head would collapse to
    a constant. On the sphere the squared distance is bounded in [0, 4] and
    gamma has a meaning that does not depend on the embedding's scale,
    which also survives the encoder being fine-tuned underneath.

    gamma is learned per centre (as its log, so it stays positive) because
    the right width is not knowable in advance and certainly not uniform.
    Its INITIAL value is not arbitrary though. Even on the sphere the
    squared distances concentrate: in 768 dimensions they sit in roughly
    [1.7, 2.3] instead of spanning [0, 4]. Since the spread of exp(-g*d2)
    across queries goes like g*exp(-g*E[d2])*sd(d2), and E[d2] is about 2,
    it peaks at g = 0.5 -- measured, not guessed. Starting at g = 1 already
    halves the differentiation between queries, and by g = 4 every unit
    fires identically and the head is a constant.
    """

    INIT_LOG_GAMMA = -0.693      # log(0.5)

    def __init__(self, dim, n_centers=64, dropout=0.1):
        super().__init__()
        self.centers = torch.nn.Parameter(torch.randn(n_centers, dim))
        self.log_gamma = torch.nn.Parameter(
            torch.full((n_centers,), self.INIT_LOG_GAMMA))
        self.dropout = torch.nn.Dropout(dropout)
        self.out = torch.nn.Linear(n_centers, 1)

    def forward(self, x):
        x = torch.nn.functional.normalize(x, dim=-1)
        c = torch.nn.functional.normalize(self.centers, dim=-1)
        d2 = (2.0 - 2.0 * (x @ c.t())).clamp_min(0.0)
        phi = torch.exp(-self.log_gamma.exp() * d2)
        # Shape (B, 1) like the MLP's last Linear, so the caller's squeeze
        # works for either head.
        return self.out(self.dropout(phi))


class DistilBertGapRegressor(torch.nn.Module):
    """DistilBERT + mean pooling + a one-hidden-layer head emitting a single
    scalar: the predicted ndcg_bm25 - ndcg_semantic for that query.

    No activation on the output. The prediction stays in nDCG units, which
    is what makes it directly interpretable as an expected difference and makes
    the decision threshold meaningful (0.0 is the theoretical optimum for an
    unbiased estimator).

    :param head_kind: "mlp" (the default, one hidden ReLU layer) or "rbf"
        (see RBFHead). Only the head changes -- encoder, pooling, losses and
        schedules are identical -- so the comparison isolates its shape.
    """

    def __init__(self, model_path=MODEL_PATH, hidden_dim=256, dropout=0.1,
                 head_kind="mlp", n_centers=64):
        super().__init__()
        if head_kind not in HEAD_KINDS:
            raise ValueError(f"head_kind must be one of {HEAD_KINDS}, got {head_kind!r}")
        self.encoder = AutoModel.from_pretrained(model_path)
        self.head_kind = head_kind
        dim = self.encoder.config.hidden_size
        if head_kind == "rbf":
            self.head = RBFHead(dim, n_centers, dropout)
        else:
            self.head = torch.nn.Sequential(
                torch.nn.Linear(dim, hidden_dim),
                torch.nn.ReLU(),
                torch.nn.Dropout(dropout),
                torch.nn.Linear(hidden_dim, 1),
            )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(mean_pool(out.last_hidden_state, attention_mask)).squeeze(-1)

    def freeze_encoder_below(self, n_trainable_layers, reinit=False):
        """Keep only the top N transformer blocks trainable. None leaves the
        whole encoder trainable, 0 freezes it entirely.

        :param reinit: discard the pretrained weights of those top blocks and
            re-initialise them from the model's own initialiser, so they are
            learned from this task alone. This is a CONTROL, not a tuning
            knob: if a router whose top blocks start from noise matches one
            that starts from the pretrained weights, then the pretrained
            representation was contributing nothing and the model is running
            on surface features -- which is the standing hypothesis here,
            given that a word count matches this router's nDCG. Re-initialising
            top layers is also a known few-sample fine-tuning technique, since
            the topmost blocks are the ones most specialised to the masked
            language modelling objective.

            Expect it to be worse: two DistilBERT blocks are ~14M parameters
            against 2590 training queries, and the frozen blocks below now
            feed their output through random weights.
        """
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
        numbers, and looks like a control that it is not. Two identical
        hyper-parameter grids were produced that way before this was caught.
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


class GapDataset(Dataset):
    def __init__(self, queries, gaps):
        self.queries = [str(q) for q in queries]
        self.gaps = np.asarray(gaps, dtype=np.float32)

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, i):
        return self.queries[i], self.gaps[i]


def make_collate(tokenizer, max_length=32):
    """Dynamic padding, float targets. return_token_type_ids=False because
    the tokenizer saved with this checkpoint emits them and DistilBERT has
    no segment embeddings to feed them to."""
    def collate(rows):
        texts, gaps = zip(*rows)
        enc = tokenizer(list(texts), padding=True, truncation=True,
                        max_length=max_length, return_tensors="pt",
                        return_token_type_ids=False)
        enc["target"] = torch.tensor(gaps, dtype=torch.float32)
        return enc
    return collate


def gap_columns(df, name):
    """The gap, with a clear failure instead of a KeyError three frames in."""
    missing = {"ndcg_bm25", "ndcg_semantic"} - set(df.columns)
    if missing:
        raise SystemExit(f"{name} has no {sorted(missing)} column(s); regenerate it "
                         f"with data/label_generator.py, which writes them")
    return (df["ndcg_bm25"] - df["ndcg_semantic"]).to_numpy(dtype=np.float64)


def warn_if_filtered(gap, name):
    """The near-ties are the whole reason to switch to regression. If the
    smallest |gap| in the file is far from zero, the epsilon filter is still
    on and the most informative examples are missing."""
    smallest = float(np.abs(gap).min()) if len(gap) else 0.0
    if smallest > 1e-3:
        print(f"WARNING: the smallest |gap| in {name} is {smallest:.4f}, so the "
              f"near-ties look filtered out. Regenerate the labels without the "
              f"epsilon threshold -- keeping them is most of the point here.")
    else:
        print(f"{name}: smallest |gap| {smallest:.4g}, near-ties present")


def routing_metrics(pred_gap, y_true, threshold, ndcg=None):
    """The same summary the classifiers report. A query is diverted to BM25
    when its predicted gap exceeds the threshold, so `pred` is 0 (bm25)
    there and 1 (semantic) elsewhere -- the encoding validation_metrics
    expects.

    :param ndcg: (ndcg_bm25, ndcg_semantic) over these queries, which lets
        the summary report the router's own mean nDCG@10."""
    pred = np.where(np.asarray(pred_gap) > threshold, 0, 1)
    return validation_metrics(pred, y_true, ndcg)


def best_on_grid(pred_gap, ndcg, grid=THRESHOLD_GRID):
    """Highest mean nDCG@10 reachable by moving the threshold, and where.
    Diagnostic only: it peeks at the labels of the split it is computed on."""
    pred_gap = np.asarray(pred_gap)
    vals = np.array([router_ndcg(np.where(pred_gap > t, 0, 1), *ndcg)
                     for t in grid])
    i = int(vals.argmax())
    return float(grid[i]), float(vals[i])


def plot_gap_diagnostics(history, train, val, threshold, ndcg_val, path,
                         best_step=None, title=""):
    """
    Six panels for a REGRESSOR, not a transcription of the classifier's
    figure.

    :param train/val: (true gap, predicted gap) from the RESTORED
        checkpoint. `train` is the fixed probe subsample, not the whole
        training set.
    :param ndcg_val: (ndcg_bm25, ndcg_semantic) for the validation queries,
        so every nDCG panel reads the score of the system actually picked.

    The panel that earns its place is the scatter. A classifier can only
    show you whether it got the side right; a regressor predicts a
    magnitude, so plotting predicted against true shows at a glance the
    shrinkage towards the mean (the cloud is squashed into a fraction of
    the vertical range), which quadrant the errors fall in, and whether
    the queries it misses are the ones with something at stake. The four
    quadrants ARE the confusion matrix, with the magnitudes still visible.

    Exact ties are dropped from ROC and the confusion matrix: sign(0) is
    not a class. They stay in the loss and in the nDCG, where they belong --
    a tie contributes the same score either way, which is the point.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    from routing.heads import _confusion_panel

    (gap_tr, pred_tr), (gap_va, pred_va) = train, val
    fig, ax = plt.subplots(2, 3, figsize=(17, 9.5))

    # --- 1. loss ---------------------------------------------------------
    h = pd.DataFrame(history)
    if "train_huber" in h:
        ax[0, 0].plot(h.step, h.train_huber, color="tab:blue", label="train (probe)")
    ax[0, 0].plot(h.step, h.val_huber, color="tab:orange", label="val")
    # Marked from the step the run actually kept, not re-derived from the
    # loss: with --select-on ndcg the two are different.
    if best_step is not None:
        ax[0, 0].axvline(best_step, ls="--", c="grey", lw=1,
                         label=f"checkpoint (step {best_step})")
    ax[0, 0].set_xlabel("step")
    ax[0, 0].set_ylabel("Huber")
    ax[0, 0].set_title("loss", fontsize=10)
    ax[0, 0].legend(fontsize=8)

    # --- 2. predicted vs true -------------------------------------------
    ax[0, 1].scatter(pred_va, gap_va, s=14, alpha=.55, color="tab:orange", label="val")
    lim = max(abs(np.asarray(gap_va)).max(), 1e-6)
    # Nearly flat once the axes are scaled to their own data, and that IS
    # the message: a calibrated model would put the points on it.
    ax[0, 1].plot([-lim, lim], [-lim, lim], ls=":", c="grey", lw=1,
                  label="identita (dove starebbe\nun modello calibrato)")
    ax[0, 1].axvline(threshold, c="tab:red", lw=1.2, label=f"soglia {threshold:+.3f}")
    ax[0, 1].axhline(0, c="grey", lw=1)
    ax[0, 1].set_xlim(np.min(pred_va) - 0.01, np.max(pred_va) + 0.01)
    ax[0, 1].set_xlabel("gap predetto")
    ax[0, 1].set_ylabel("gap vero")
    ax[0, 1].set_title("predetto vs vero: a destra della linea rossa\n"
                       "vengono dirottate, sopra lo zero doveva accadere", fontsize=10)
    ax[0, 1].legend(fontsize=8)

    # --- 3. ROC ----------------------------------------------------------
    for name, (g, p), color in (("train", (gap_tr, pred_tr), "tab:blue"),
                                ("val", (gap_va, pred_va), "tab:orange")):
        g, p = np.asarray(g), np.asarray(p)
        nz = g != 0
        if nz.sum() < 3 or len(np.unique(g[nz] > 0)) < 2:
            continue
        y = (g[nz] > 0).astype(int)
        fpr, tpr, _ = roc_curve(y, p[nz])
        ax[0, 2].plot(fpr, tpr, color=color,
                      label=f"{name} AUC {roc_auc_score(y, p[nz]):.3f} (n={nz.sum()})")
    ax[0, 2].plot([0, 1], [0, 1], ls=":", c="grey", lw=1, label="caso")
    ax[0, 2].set_xlabel("FPR")
    ax[0, 2].set_ylabel("TPR")
    ax[0, 2].set_title("ROC (positivo = vince bm25)", fontsize=10)
    ax[0, 2].legend(fontsize=8)

    # --- 4. nDCG as a function of the threshold --------------------------
    # A grid spanning the PREDICTIONS, not the fixed THRESHOLD_GRID: the
    # predictions are shrunk into a narrow band, and a grid chosen in
    # advance can miss it almost entirely.
    grid = np.linspace(np.min(pred_va), np.max(pred_va), 300)
    pv = np.asarray(pred_va)
    vals = np.array([router_ndcg(np.where(pv > t, 0, 1), *ndcg_val) for t in grid])
    sem_only = float(np.mean(ndcg_val[1]))
    ax[1, 0].plot(grid, vals, color="tab:green")
    # The always-semantic system, measured on the same queries: below this
    # line the router is worse than not routing at all.
    ax[1, 0].axhline(sem_only, c="grey", lw=1, ls=":",
                     label=f"solo denso {sem_only:.4f}")
    ax[1, 0].axvline(threshold, c="tab:red", lw=1.2,
                     label=f"configurata {threshold:+.3f} -> {vals[np.argmin(np.abs(grid - threshold))]:.4f}")
    ax[1, 0].axvline(grid[vals.argmax()], ls="--", c="grey", lw=1,
                     label=f"migliore {grid[vals.argmax()]:+.3f} -> {vals.max():.4f}")
    ax[1, 0].set_xlabel("soglia decisionale")
    ax[1, 0].set_ylabel("nDCG@10 medio del router")
    ax[1, 0].set_title("nDCG al variare del punto operativo (val)", fontsize=10)
    ax[1, 0].legend(fontsize=8)

    # --- 5. confusion matrix at the shipped threshold --------------------
    g, p = np.asarray(gap_va), np.asarray(pred_va)
    nz = g != 0
    _confusion_panel(ax[1, 1], np.where(g[nz] > 0, 0, 1),
                     np.where(p[nz] > threshold, 0, 1), "val, alla soglia configurata")

    # --- 6. numbers ------------------------------------------------------
    ax[1, 2].axis("off")
    routed = p > threshold
    lines = [title, ""]
    for name, gg, pp in (("train (probe)", np.asarray(gap_tr), np.asarray(pred_tr)),
                         ("val", g, p)):
        m = gg != 0
        auc = (roc_auc_score((gg[m] > 0).astype(int), pp[m])
               if m.sum() > 2 and len(np.unique(gg[m] > 0)) == 2 else float("nan"))
        lines += [f"{name}: n={len(gg)}  pareggi={int((gg == 0).sum())}",
                  f"   AUC      {auc:.3f}",
                  f"   spearman {spearmanr(pp, gg).statistic:+.3f}",
                  f"   MAE      {np.abs(pp - gg).mean():.4f}", ""]
    lines += [f"predizioni in [{p.min():+.4f}, {p.max():+.4f}]",
              f"gap veri in   [{g.min():+.4f}, {g.max():+.4f}]",
              "",
              f"dirottate {int(routed.sum())} di {len(p)} ({routed.mean():.1%})",
              f"nDCG del router {router_ndcg(np.where(routed, 0, 1), *ndcg_val):.4f}",
              f"solo denso      {sem_only:.4f}"]
    ax[1, 2].text(0, 1, "\n".join(lines), va="top", ha="left", fontsize=10,
                  family="monospace", transform=ax[1, 2].transAxes)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  diagnostics written to {path}", flush=True)


@torch.no_grad()
def predict(model, loader, device):
    """Predicted gaps for a whole loader, plus the mean Huber loss."""
    model.eval()
    preds = []
    for batch in loader:
        batch.pop("target", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            out = model(**batch)
        preds.append(out.float().cpu().numpy())
    return np.concatenate(preds)


def train(train_df, eval_df, model_path=MODEL_PATH, epochs=3, batch_size=64,
          encoder_lr=2e-5, head_lr=1e-3, hidden_dim=256, dropout=0.1,
          max_length=32, eval_every=500, warmup_ratio=0.06, huber_delta=0.15,
          decision_threshold=0.0, trainable_layers=None, out_path=None,
          seed=42, verbose=True, head_kind="mlp", n_centers=64,
          plot_path=None, train_probe=500, select_on="loss",
          reinit_top=False):
    """
    Fits the regressor, saves a torch checkpoint, and writes the
    per-validation history next to it as <stem>_history.csv.

    There is no early stopping: the run always completes `epochs` epochs and
    the validations only decide which state is kept. The kept state is the
    one with the lowest validation Huber loss -- NOT the highest nDCG, which
    is a high-variance statistic whose maximum over many evaluations mostly
    picks the lucky one. The nDCG is reported at every validation, at the
    configured decision threshold and at the best threshold on the grid, so
    both the shipped operating point and its headroom are visible.
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = DistilBertGapRegressor(model_path, hidden_dim, dropout,
                                   head_kind=head_kind, n_centers=n_centers).to(device)
    model.freeze_encoder_below(trainable_layers, reinit=reinit_top)
    if reinit_top:
        print(f"top {trainable_layers} encoder block(s) re-initialised: "
              f"pretrained weights discarded above the frozen part")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"training {trainable / 1e6:.1f}M parameters on {device}")

    gap_train = gap_columns(train_df, "the training set")
    gap_val = gap_columns(eval_df, "the eval set")
    warn_if_filtered(gap_train, "training set")
    y_val = encode_labels(eval_df["label"]).to_numpy()

    collate = make_collate(tokenizer, max_length)
    train_loader = DataLoader(GapDataset(train_df["query"], gap_train),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=4,
                              drop_last=len(train_df) > batch_size)
    val_loader = DataLoader(GapDataset(eval_df["query"], gap_val),
                            batch_size=256, shuffle=False, collate_fn=collate)

    # A FIXED subsample of the training set, drawn once, for the train-side
    # loss curve and ROC. Running the whole training set through the encoder
    # at every validation would multiply the cost of the run for a curve
    # that a few hundred queries already trace.
    probe_idx = np.random.default_rng(seed).permutation(len(train_df))[:train_probe]
    gap_probe = gap_train[probe_idx]

    # The two per-query nDCG@10 columns of the validation split: every
    # reported figure scores each query with the system the router chose for
    # it, so both are needed and neither is a reference point.
    ndcg_val = (eval_df["ndcg_bm25"].to_numpy(), eval_df["ndcg_semantic"].to_numpy())
    print(f"dev, sistema sempre-denso: nDCG@10 {ndcg_val[1].mean():.4f}   "
          f"sempre-bm25 {ndcg_val[0].mean():.4f}")
    probe_loader = DataLoader(
        GapDataset(train_df["query"].iloc[probe_idx], gap_probe),
        batch_size=256, shuffle=False, collate_fn=collate)

    # Huber, not MSE: the large-|gap| examples are the ones that decide the
    # router's nDCG, but they are also where a single missing judgement swings the
    # target by a lot. Huber keeps their influence linear instead of squared.
    loss_fn = torch.nn.HuberLoss(delta=huber_delta)

    param_groups = []
    enc_params = [p for p in model.encoder.parameters() if p.requires_grad]
    if enc_params:
        param_groups.append({"params": enc_params, "lr": encoder_lr})
    param_groups.append({"params": model.head.parameters(), "lr": head_lr})
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)

    total_steps = max(len(train_loader) * epochs, 1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * warmup_ratio), total_steps)

    # "loss" keeps the lowest validation Huber; "ndcg" keeps the highest mean
    # nDCG@10 of the router on dev, averaged over the last SMOOTH_WINDOW
    # validations. The loss is an average over every dev query and so is
    # measured well; the nDCG depends only on the queries that cross the
    # threshold and is not, which is what the smoothing is for.
    # "loss" is minimised, "ndcg" and "f1" are maximised and both take the
    # maximum over every validation of the run, so both get the moving
    # average. See SMOOTH_WINDOW in routing/heads.py.
    select_key = select_on if select_on != "loss" else None
    best_score, best_state, step, best_step = -float("inf"), None, 0, None
    seen = []
    out_path = Path(out_path or CHECKPOINTS_DIR / "router_gap_reg.pt")
    history = []

    def validate():
        pred_gap = predict(model, val_loader, device)
        val_loss = float(torch.nn.functional.huber_loss(
            torch.from_numpy(pred_gap), torch.from_numpy(gap_val.astype(np.float32)),
            delta=huber_delta))
        mae = float(np.abs(pred_gap - gap_val).mean())
        rho = float(spearmanr(pred_gap, gap_val).statistic)
        stats = routing_metrics(pred_gap, y_val, decision_threshold, ndcg_val)
        t_best, ndcg_best = best_on_grid(pred_gap, ndcg_val)
        train_loss = float(torch.nn.functional.huber_loss(
            torch.from_numpy(predict(model, probe_loader, device)),
            torch.from_numpy(gap_probe.astype(np.float32)), delta=huber_delta))
        return val_loss, mae, rho, stats, t_best, ndcg_best, train_loss

    for epoch in range(epochs):
        for batch in train_loader:
            model.train()
            target = batch.pop("target").to(device)
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device == "cuda"):
                out = model(**batch)
            loss = loss_fn(out.float(), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            step += 1

            if step % eval_every == 0:
                val_loss, mae, rho, stats, t_best, ndcg_best, train_loss = validate()
                history.append({"step": step, "epoch": epoch + 1,
                                "train_huber": train_loss,
                                "val_huber": val_loss, "mae": mae, "spearman": rho,
                                "threshold": decision_threshold, **stats,
                                "best_threshold": t_best, "best_ndcg": ndcg_best})
                if verbose:
                    print(f"  step {step:6d}  huber {val_loss:.4f}  MAE {mae:.4f}  "
                          f"rho {rho:+.3f}  routed {stats['routed']:>5}  "
                          f"P(bm25) {stats['precision_bm25']:.3f}  "
                          f"f1 {stats['f1']:.3f}  "
                          f"ndcg {stats['ndcg']:.4f}  |  best {ndcg_best:.4f} "
                          f"@ t={t_best:+.3f}", flush=True)
                if select_key is not None:
                    seen.append(stats[select_key])
                score = (float(np.mean(seen[-SMOOTH_WINDOW:])) if select_key
                         else -val_loss)
                if score > best_score + 1e-5:
                    best_score, best_step = score, step
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}

    if best_state is None:
        val_loss, mae, rho, stats, t_best, ndcg_best, train_loss = validate()
        history.append({"step": step, "epoch": epochs,
                        "train_huber": train_loss, "val_huber": val_loss,
                        "mae": mae, "spearman": rho,
                        "threshold": decision_threshold, **stats,
                        "best_threshold": t_best, "best_ndcg": ndcg_best})
        print(f"  final  huber {val_loss:.4f}  MAE {mae:.4f}  rho {rho:+.3f}  "
              f"routed {stats['routed']}  ndcg {stats['ndcg']:.4f}", flush=True)
    else:
        model.load_state_dict(best_state)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_path": model_path, "hidden_dim": hidden_dim,
                "dropout": dropout, "max_length": max_length,
                "threshold": decision_threshold,
                "head_kind": head_kind, "n_centers": n_centers}, out_path)
    print(f"checkpoint saved to {out_path}")

    if plot_path:
        # Predictions from the RESTORED checkpoint, so every panel describes
        # the model that was just saved rather than the last epoch's.
        plot_gap_diagnostics(
            history,
            train=(gap_probe, predict(model, probe_loader, device)),
            val=(gap_val, predict(model, val_loader, device)),
            threshold=decision_threshold, ndcg_val=ndcg_val, path=plot_path,
            best_step=best_step,
            title=f"gap router  head={head_kind} layers={trainable_layers} "
                  f"bs={batch_size} delta={huber_delta} lr={encoder_lr}/{head_lr}")

    history_df = pd.DataFrame(history)
    history_path = out_path.with_name(out_path.stem + "_history.csv")
    history_df.to_csv(history_path, index=False)
    print(f"history saved to {history_path}")
    return model, history_df


class GapRouter:
    """
    Inference wrapper with the same outer API as NeuralRouter and
    FineTunedRouter (predict / route_batch / transformer), so evaluator.py
    takes it without changes.

    The threshold is a first-class parameter here, unlike the classifiers
    where it was implicit in argmax: a query goes to BM25 when its predicted
    gap exceeds it. 0.0 is the theoretical optimum for an unbiased
    estimator; in practice tune it on a split you do not report on.
    """

    def __init__(self, checkpoint=None, threshold=None, batch_size=256):
        self.checkpoint = Path(checkpoint or CHECKPOINTS_DIR / "router_gap_reg.pt")
        self.batch_size = batch_size
        self._threshold = threshold
        self.classes_ = np.array([0, 1])
        self._model = None
        self._tokenizer = None
        self.max_length = 32

    @property
    def device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._model is None:
            ckpt = torch.load(self.checkpoint, map_location="cpu")
            # .get() for the two head fields: checkpoints written before the
            # rbf head existed are mlp ones and carry neither.
            self._model = DistilBertGapRegressor(ckpt["model_path"], ckpt["hidden_dim"],
                                                 ckpt["dropout"],
                                                 head_kind=ckpt.get("head_kind", "mlp"),
                                                 n_centers=ckpt.get("n_centers", 64))
            self._model.load_state_dict(ckpt["state_dict"])
            self._model.to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(ckpt["model_path"])
            self.max_length = ckpt["max_length"]
            if self._threshold is None:
                self._threshold = ckpt.get("threshold", 0.0)
        return self._model, self._tokenizer

    @property
    def threshold(self):
        self._load()
        return self._threshold

    @torch.no_grad()
    def predict_gap(self, queries):
        """Predicted ndcg_bm25 - ndcg_semantic, in nDCG units. This is the
        model's actual output; everything else here is derived from it."""
        model, tokenizer = self._load()
        queries = [str(q) for q in queries]
        out = []
        for start in range(0, len(queries), self.batch_size):
            enc = tokenizer(queries[start:start + self.batch_size], padding=True,
                            truncation=True, max_length=self.max_length,
                            return_tensors="pt",
                            return_token_type_ids=False).to(self.device)
            out.append(model(**enc).float().cpu().numpy())
        return np.concatenate(out)

    def predict(self, queries):
        return np.where(self.predict_gap(queries) > self.threshold, 0, 1)

    def predict_proba(self, queries):
        """(n, 2) shaped like a classifier's output, for the code paths that
        expect one (threshold sweeps, the confidence-gated variants).

        NOT a calibrated probability -- it is a fixed monotone squashing of
        the predicted gap, so orderings and threshold sweeps behave, but the
        numbers must never be reported as probabilities. Use predict_gap
        when the value itself matters.
        """
        gap = self.predict_gap(queries)
        p_bm25 = 1.0 / (1.0 + np.exp(-gap / 0.1))
        return np.column_stack([p_bm25, 1.0 - p_bm25])

    def route_batch(self, queries):
        return [ID2LABEL[int(p)] for p in self.predict(queries)]

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(route=self.route_batch(df["query"].tolist()))
        )


def main():
    parser = argparse.ArgumentParser(
        description="Train the end-to-end gap-regression router")
    parser.add_argument("--dev", required=True,
                        help="labelled queries parquet to validate on; must carry "
                             "ndcg_bm25 and ndcg_semantic")
    parser.add_argument("--train", default="./labeled_queries.parquet",
                        help="training labels. Should be generated WITHOUT the "
                             "epsilon near-tie filter: the near-ties are valid "
                             "examples here, with a target near zero")
    parser.add_argument("--model-path", default=MODEL_PATH)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--encoder-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--max-length", type=int, default=32)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--warmup-ratio", type=float, default=0.06)
    parser.add_argument("--huber-delta", type=float, default=0.15,
                        help="below this residual Huber is quadratic, above it "
                             "linear. Lower = more robust to the qrel outliers")
    parser.add_argument("--decision-threshold", type=float, default=0.0,
                        help="divert to BM25 when the predicted gap exceeds this. "
                             "0.0 is optimal for an unbiased estimator; tune it on "
                             "a split you do not report on")
    parser.add_argument("--trainable-layers", type=int, default=None,
                        help="unfreeze only the top N transformer blocks "
                             "(default: the whole encoder; 0 freezes it entirely)")
    parser.add_argument("--max-train", type=int, default=None,
                        help="subsample the training set (smoke tests only)")
    parser.add_argument("--head", default="mlp", choices=HEAD_KINDS,
                        help="shape of the head on top of the pooled encoder "
                             "output: 'mlp' splits the space with hyperplanes, "
                             "'rbf' with localized units around learned prototypes")
    parser.add_argument("--rbf-centers", type=int, default=64,
                        help="number of radial units; ignored by --head mlp")
    parser.add_argument("--select-on", default="loss", choices=SELECT_ON,
                        help="which checkpoint to keep: 'loss' the lowest validation "
                             "Huber, 'ndcg' the highest mean nDCG@10 of the router on "
                             "--dev, 'f1' the highest macro F1 -- which counts queries "
                             "instead of weighting them by what the decision was worth, "
                             "so it can prefer a checkpoint with a lower nDCG. The two "
                             "maximised criteria are averaged over the last few "
                             "validations")
    parser.add_argument("--plot", default=None,
                        help="where to write the diagnostics figure (default: "
                             "artifacts/plots/<checkpoint name>.png)")
    parser.add_argument("--no-plot", action="store_true")
    parser.add_argument("--train-probe", type=int, default=500,
                        help="training queries used for the train-side loss curve "
                             "and ROC; the whole set at every validation would "
                             "dominate the run's cost")
    parser.add_argument("--reinit-top-layers", action="store_true",
                        help="discard the pretrained weights of the trainable "
                             "encoder blocks and learn them from scratch. A "
                             "control: if the result is unchanged, the "
                             "pretrained representation was not being used")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    train_df = pd.read_parquet(args.train)
    if args.max_train and args.max_train < len(train_df):
        train_df = train_df.sample(n=args.max_train, random_state=args.seed)
        print(f"subsampled the training set to {len(train_df)} queries")
    eval_df = pd.read_parquet(args.dev)
    print(f"train {len(train_df)} / dev {len(eval_df)} queries")

    # Derived from the checkpoint name, so two runs written to different
    # --out values do not overwrite each other's figure.
    stem = Path(args.out).stem if args.out else "router_gap_reg"
    # Marked in the figure name so a control run cannot silently overwrite
    # the figure of the run it is meant to be compared against.
    if args.reinit_top_layers and not args.out:
        stem += "_reinit"
    plot_path = None if args.no_plot else (
        args.plot or str(Path("./artifacts/plots") / f"{stem}.png"))

    train(train_df, eval_df, model_path=args.model_path, epochs=args.epochs,
          batch_size=args.batch_size, encoder_lr=args.encoder_lr,
          head_lr=args.head_lr, hidden_dim=args.hidden_dim, dropout=args.dropout,
          max_length=args.max_length, eval_every=args.eval_every,
          warmup_ratio=args.warmup_ratio, huber_delta=args.huber_delta,
          decision_threshold=args.decision_threshold,
          trainable_layers=args.trainable_layers, out_path=args.out,
          seed=args.seed, head_kind=args.head, n_centers=args.rbf_centers,
          plot_path=plot_path, train_probe=args.train_probe,
          select_on=args.select_on, reinit_top=args.reinit_top_layers)


if __name__ == "__main__":
    main()
