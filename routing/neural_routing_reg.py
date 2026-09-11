"""
End-to-end router as a REGRESSION on the nDCG gap.

Why this exists. The routing gain is linear in the gap:

    gain = sum over the diverted queries of (ndcg_bm25 - ndcg_semantic)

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
that explains little variance can still gain if its errors sit on the
near-ties, where they cost nothing. Judge this on `gain`, exactly as the
classifiers had to be judged on `gain` rather than accuracy.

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
# Same gain / precision / recall summary the other two routers print, so all
# three are read off the same scale.
from routing.heads import validation_metrics
# Shared with the classification router on purpose: the sentence vector must
# be formed identically or the comparison measures pooling, not the target.
from routing.neural_routing_full import MODEL_PATH, mean_pool

CHECKPOINTS_DIR = Path("./artifacts/finetuned")

# Grid used only to REPORT what the best achievable threshold would have
# been on the validation set. It is never used to select the checkpoint --
# that stays on the loss -- and the threshold actually shipped must be tuned
# on a split that is not the one you report on.
THRESHOLD_GRID = np.linspace(-0.20, 0.40, 61)


class LengthPrior:
    """
    gap ~ a + b * log1p(number of words), fitted by least squares.

    Query length is a real but weak predictor of the gap: measured on the
    dev split it correlates -0.18 with the true gap, while the fine-tuned
    regressor's own output correlates -0.51 with it. In other words the
    network spends most of its capacity re-deriving length, and overweights
    it roughly threefold -- at equal budget it then scores +0.0041 against
    the +0.0039 of literally counting words.

    Stratifying by length shows there IS something underneath: within the
    long-query stratum the model still orders at rho +0.21 while length
    there is actively misleading (-0.09). That signal never surfaces,
    because the global length prior pushes every long query to the bottom
    of the ranking, below the decision threshold.

    Subtracting this prior from the target is what lets it surface. The
    network is trained on the residual, so re-deriving length earns it
    nothing, and at inference the two parts are added back: the prior keeps
    contributing what it genuinely predicts. Two parameters, fitted on the
    training split only, and carried inside the checkpoint.
    """

    def __init__(self, a=0.0, b=0.0):
        self.a, self.b = float(a), float(b)

    @staticmethod
    def _x(queries):
        return np.log1p([len(str(q).split()) for q in queries])

    @classmethod
    def fit(cls, queries, gap):
        x = cls._x(queries)
        if x.std() == 0:            # every query the same length: intercept only
            return cls(float(np.mean(gap)), 0.0)
        b, a = np.polyfit(x, np.asarray(gap, dtype=np.float64), 1)
        return cls(a, b)

    def __call__(self, queries):
        return self.a + self.b * self._x(queries)

    def __repr__(self):
        return f"gap ~ {self.a:+.4f} {self.b:+.4f}*log1p(words)"


class DistilBertGapRegressor(torch.nn.Module):
    """DistilBERT + mean pooling + a one-hidden-layer head emitting a single
    scalar: the predicted ndcg_bm25 - ndcg_semantic for that query.

    No activation on the output. The prediction stays in nDCG units, which
    is what makes it directly interpretable as an expected gain and makes
    the decision threshold meaningful (0.0 is the theoretical optimum for an
    unbiased estimator).
    """

    def __init__(self, model_path=MODEL_PATH, hidden_dim=256, dropout=0.1):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_path)
        dim = self.encoder.config.hidden_size
        self.head = torch.nn.Sequential(
            torch.nn.Linear(dim, hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden_dim, 1),
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        return self.head(mean_pool(out.last_hidden_state, attention_mask)).squeeze(-1)

    def freeze_encoder_below(self, n_trainable_layers):
        """Keep only the top N transformer blocks trainable. None leaves the
        whole encoder trainable, 0 freezes it entirely."""
        if n_trainable_layers is None:
            return
        for p in self.encoder.parameters():
            p.requires_grad = False
        if n_trainable_layers > 0:
            for block in self.encoder.transformer.layer[-n_trainable_layers:]:
                for p in block.parameters():
                    p.requires_grad = True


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


def routing_metrics(pred_gap, y_true, gap, threshold):
    """The same summary the classifiers report. A query is diverted to BM25
    when its predicted gap exceeds the threshold, so `pred` is 0 (bm25)
    there and 1 (semantic) elsewhere -- the encoding validation_metrics
    expects."""
    pred = np.where(np.asarray(pred_gap) > threshold, 0, 1)
    return validation_metrics(pred, y_true, gap)


def best_on_grid(pred_gap, gap, grid=THRESHOLD_GRID):
    """Highest gain per query reachable by moving the threshold, and where.
    Diagnostic only: it peeks at the labels of the split it is computed on."""
    pred_gap = np.asarray(pred_gap)
    gains = np.array([gap[pred_gap > t].sum() / len(gap) for t in grid])
    i = int(gains.argmax())
    return float(grid[i]), float(gains[i])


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
          seed=42, verbose=True, residualize_length=False):
    """
    Fits the regressor, saves a torch checkpoint, and writes the
    per-validation history next to it as <stem>_history.csv.

    There is no early stopping: the run always completes `epochs` epochs and
    the validations only decide which state is kept. The kept state is the
    one with the lowest validation Huber loss -- NOT the highest gain, which
    is a high-variance statistic whose maximum over many evaluations mostly
    picks the lucky one. The gain is reported at every validation, at the
    configured decision threshold and at the best threshold on the grid, so
    both the shipped operating point and its headroom are visible.
    """
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = DistilBertGapRegressor(model_path, hidden_dim, dropout).to(device)
    model.freeze_encoder_below(trainable_layers)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"training {trainable / 1e6:.1f}M parameters on {device}")

    gap_train = gap_columns(train_df, "the training set")
    gap_val = gap_columns(eval_df, "the eval set")
    warn_if_filtered(gap_train, "training set")
    y_val = encode_labels(eval_df["label"]).to_numpy()

    # With the prior on, the network is fitted to the residual and the
    # prior is added back at every use. prior_val stays zero otherwise, so
    # the whole of the code below is unchanged in the default case.
    prior = LengthPrior.fit(train_df["query"], gap_train) if residualize_length else None
    if prior is not None:
        print(f"length prior fitted on train: {prior}")
        target_train = gap_train - prior(train_df["query"])
        prior_val = prior(eval_df["query"])
        print(f"  residual target: sd {target_train.std():.4f} "
              f"against {gap_train.std():.4f} of the raw gap")
    else:
        target_train = gap_train
        prior_val = np.zeros(len(gap_val))

    collate = make_collate(tokenizer, max_length)
    train_loader = DataLoader(GapDataset(train_df["query"], target_train),
                              batch_size=batch_size, shuffle=True,
                              collate_fn=collate, num_workers=4,
                              drop_last=len(train_df) > batch_size)
    val_loader = DataLoader(GapDataset(eval_df["query"], gap_val),
                            batch_size=256, shuffle=False, collate_fn=collate)

    # Huber, not MSE: the large-|gap| examples are the ones that matter for
    # the gain, but they are also where a single missing judgement swings the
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

    best_loss, best_state, step = float("inf"), None, 0
    out_path = Path(out_path or CHECKPOINTS_DIR / "router_gap_reg.pt")
    history = []

    def validate():
        # What the head emits is the residual when the prior is on, so the
        # loss -- the quantity the checkpoint is selected by -- is measured
        # against the residual target, while every routing statistic uses
        # the reconstructed gap, which is what the router actually decides
        # on. With no prior the two coincide and nothing changes.
        resid = predict(model, val_loader, device)
        pred_gap = resid + prior_val
        val_loss = float(torch.nn.functional.huber_loss(
            torch.from_numpy(resid),
            torch.from_numpy((gap_val - prior_val).astype(np.float32)),
            delta=huber_delta))
        mae = float(np.abs(pred_gap - gap_val).mean())
        rho = float(spearmanr(pred_gap, gap_val).statistic)
        stats = routing_metrics(pred_gap, y_val, gap_val, decision_threshold)
        t_best, gain_best = best_on_grid(pred_gap, gap_val)
        return val_loss, mae, rho, stats, t_best, gain_best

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
                val_loss, mae, rho, stats, t_best, gain_best = validate()
                history.append({"step": step, "epoch": epoch + 1,
                                "val_huber": val_loss, "mae": mae, "spearman": rho,
                                "threshold": decision_threshold, **stats,
                                "best_threshold": t_best, "best_gain": gain_best})
                if verbose:
                    print(f"  step {step:6d}  huber {val_loss:.4f}  MAE {mae:.4f}  "
                          f"rho {rho:+.3f}  routed {stats['routed']:>5}  "
                          f"P(bm25) {stats['precision_bm25']:.3f}  "
                          f"gain {stats['gain']:+.4f}  |  best {gain_best:+.4f} "
                          f"@ t={t_best:+.3f}", flush=True)
                if val_loss < best_loss - 1e-5:
                    best_loss = val_loss
                    best_state = {k: v.detach().cpu().clone()
                                  for k, v in model.state_dict().items()}

    if best_state is None:
        val_loss, mae, rho, stats, t_best, gain_best = validate()
        history.append({"step": step, "epoch": epochs, "val_huber": val_loss,
                        "mae": mae, "spearman": rho,
                        "threshold": decision_threshold, **stats,
                        "best_threshold": t_best, "best_gain": gain_best})
        print(f"  final  huber {val_loss:.4f}  MAE {mae:.4f}  rho {rho:+.3f}  "
              f"routed {stats['routed']}  gain {stats['gain']:+.4f}", flush=True)
    else:
        model.load_state_dict(best_state)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_path": model_path, "hidden_dim": hidden_dim,
                "dropout": dropout, "max_length": max_length,
                "threshold": decision_threshold,
                # None for a plain run; [a, b] when the head predicts the
                # residual and the prior has to be added back at inference.
                "length_prior": None if prior is None else [prior.a, prior.b]},
               out_path)
    print(f"checkpoint saved to {out_path}")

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
        self._prior = None
        self.max_length = 32

    @property
    def device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _load(self):
        if self._model is None:
            ckpt = torch.load(self.checkpoint, map_location="cpu")
            self._model = DistilBertGapRegressor(ckpt["model_path"], ckpt["hidden_dim"],
                                                 ckpt["dropout"])
            self._model.load_state_dict(ckpt["state_dict"])
            self._model.to(self.device).eval()
            self._tokenizer = AutoTokenizer.from_pretrained(ckpt["model_path"])
            self.max_length = ckpt["max_length"]
            # Absent in checkpoints written before --residualize-length
            # existed, which is exactly the no-prior case.
            lp = ckpt.get("length_prior")
            self._prior = None if lp is None else LengthPrior(*lp)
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
        model's actual output; everything else here is derived from it.

        When the checkpoint carries a length prior, the head emits only the
        residual and the prior is added back here -- so callers always see
        a full predicted gap and nothing downstream needs to know."""
        model, tokenizer = self._load()
        queries = [str(q) for q in queries]
        out = []
        for start in range(0, len(queries), self.batch_size):
            enc = tokenizer(queries[start:start + self.batch_size], padding=True,
                            truncation=True, max_length=self.max_length,
                            return_tensors="pt",
                            return_token_type_ids=False).to(self.device)
            out.append(model(**enc).float().cpu().numpy())
        pred = np.concatenate(out)
        return pred if self._prior is None else pred + self._prior(queries)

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
    parser.add_argument("--residualize-length", action="store_true",
                        help="fit gap ~ a + b*log1p(words) on train and train the "
                             "network on the residual, adding the prior back at "
                             "inference. Stops the head from spending its capacity "
                             "re-deriving query length, which is what it does by "
                             "default (its output correlates -0.51 with length "
                             "against the -0.18 length itself earns)")
    parser.add_argument("--seed", type=int, default=42)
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
          max_length=args.max_length, eval_every=args.eval_every,
          warmup_ratio=args.warmup_ratio, huber_delta=args.huber_delta,
          decision_threshold=args.decision_threshold,
          trainable_layers=args.trainable_layers, out_path=args.out,
          seed=args.seed, residualize_length=args.residualize_length)


if __name__ == "__main__":
    main()
