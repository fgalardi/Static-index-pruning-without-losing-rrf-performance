"""
Classification heads for the frozen-embedder router.

This lives in its own module on purpose. Pickle stores a class by its
import path, so a class defined in a file that gets run as a script is
recorded as `__main__.TheClass` -- and any *other* entry point that later
loads the artifact (evaluator.py, an analysis snippet, run_zero_shot.py)
fails with "Can't get attribute 'TheClass' on <module '__main__'>".
Defining it here means it is always `routing.heads.TorchMLPHead`,
whichever script does the training.
"""
from pathlib import Path

import numpy as np
import torch

# Selection criteria for the checkpoint kept by early stopping. Every one of
# them but "loss" is a key of the validation_metrics dict below, which is how
# the routers read it without knowing the criterion.
#
# "accuracy" is the plain fraction of correct decisions, and it is the weakest
# of the four on this data: with the classes at roughly 58/42 it scores 0.58
# for answering "semantic" every time, which is exactly the collapse the
# routers already tend towards. It is here to be reported against macro F1,
# not because it is a better target.
SELECT_ON = ("loss", "ndcg", "f1", "accuracy")

# How many consecutive validations a MAXIMISED criterion ("ndcg", "f1",
# "accuracy") averages before comparing.
#
# The router's nDCG on the validation split is the objective, but it is a
# high-variance statistic: it depends only on the queries that cross the
# decision threshold, a few dozen out of a few hundred, so each measurement
# carries a standard error around 0.004. Taking the maximum over ~26
# validations of a run therefore picks the luckiest measurement, not the
# best model, and inflates the reported value by roughly 2.5 standard
# errors.
#
# The true quality of adjacent checkpoints is nearly identical while the
# measurement noise is independent, so averaging three consecutive
# validations is close to measuring the same model three times: the signal
# survives, the noise divides by sqrt(3), and the inflation roughly halves.
# It does not remove the bias -- only selecting on the loss does that, being
# an average over every validation query, where the nDCG of a router that
# diverts few queries rests on those few. Macro F1 sits in between: it is an
# average over every validation query like the loss, so it is far less noisy
# than the nDCG, but it is still a maximum over the run and so still smoothed.
SMOOTH_WINDOW = 3

# Training objectives.
#   "bce"      -- plain cross-entropy: every query counts the same, whether
#                 the routing decision is worth 0.001 or 0.4 of nDCG.
#   "weighted" -- cross-entropy weighted by |d_i|, where d_i = ndcg_bm25_i -
#                 ndcg_semantic_i is how much the choice is worth on query i.
#                 This is the cost-sensitive reduction of maximising the
#                 router's expected nDCG: under a stochastic policy,
#                 E[nDCG] = sum_i (ndcg_semantic_i + p_i * d_i), and the only
#                 term the model controls is sum_i p_i * d_i, whose maximiser
#                 is weighted classification with label sign(d_i) and weight
#                 |d_i|.
#
#                 Weighting rather than optimising sum_i p_i * d_i directly
#                 is deliberate. That objective is linear in p, so its optimum
#                 is a saturated deterministic policy: the head would stop
#                 producing usable probabilities, which kills both calibration
#                 and any later threshold tuning. The weighted form keeps a
#                 proper scoring rule and buys the same thing -- near-ties stop
#                 driving the gradient.
LOSSES = ("bce", "weighted")

# Objectives for the REGRESSION head (TorchMLPRegressor), whose target is the
# gap itself rather than its sign.
#   "mse"   -- squared error. It penalises an error on a |gap| of 0.4 sixteen
#              times as hard as one on 0.1. That is roughly the right shape
#              for a decision whose regret IS |gap|, and exactly the wrong
#              shape for a target whose largest values are also its noisiest:
#              with the classes' nDCG correlated and about one judged
#              document per query, the conditional mean the squared error
#              converges to is shrunk hard towards mean(gap), which is
#              negative here. Expect the predictions to sit in a narrow band
#              on the semantic side of zero; that is the estimator behaving,
#              not failing, and it is what the tuned threshold is for.
#   "huber" -- quadratic below huber_delta, linear above. Same ordering of
#              the predictions, with the large residuals kept from dominating.
REG_LOSSES = ("mse", "huber")

# Quantile at which |gap| is winsorised for the weighted loss. The per-query
# gap carries a substantial amount of measurement noise (how many of a
# query's relevant documents happen to be judged), and weighting by it
# hands the largest gradients to the largest gaps -- exactly where a
# spurious one does the most damage. Clipping the top decile costs almost
# nothing on the real signal and bounds that failure.
GAP_CLIP_QUANTILE = 0.9


def gap_weights(gap, clip_quantile=GAP_CLIP_QUANTILE):
    """
    |gap| winsorised, then normalised to mean 1.

    The normalisation matters: without it the average weight is ~0.15 on
    this data, which silently scales the gradients down by the same factor
    and makes the learning rate mean something different than it does under
    "bce". With it, the two objectives are comparable at the same --lr.
    """
    w = np.abs(np.asarray(gap, dtype=np.float64))
    if not len(w):
        return w.astype(np.float32)
    w = np.minimum(w, np.quantile(w, clip_quantile))
    mean = w.mean()
    # All-zero gaps would make every example weightless; fall back to
    # uniform rather than dividing by zero.
    return (w / mean if mean > 0 else np.ones_like(w)).astype(np.float32)


def _confusion_panel(ax, y_true, pred, title):
    """Confusion matrix drawn by hand: 2x2 with the counts written in, which
    is more readable at this size than sklearn's default display."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    ax.imshow(cm, cmap="Blues")
    acc = (np.asarray(pred) == np.asarray(y_true)).mean()
    ax.set_title(f"{title}  (acc {acc:.3f})", fontsize=10)
    ax.set_xticks([0, 1], ["pred bm25", "pred semantic"], fontsize=8)
    ax.set_yticks([0, 1], ["true bm25", "true semantic"], fontsize=8)
    # imshow normalises to [min, max], not [0, max], so the text colour has
    # to be chosen on the NORMALISED value -- otherwise a middling count in
    # a matrix with a high floor gets white text on a pale cell.
    lo, hi = cm.min(), cm.max()
    span = (hi - lo) or 1
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=13,
                    color="white" if (cm[i, j] - lo) / span > 0.55 else "black")


def plot_diagnostics(history, train, val, path, title="", x_label="epoch",
                     y_label="cross-entropy"):
    """
    Training diagnostics in one figure, four panels and nothing else: the
    loss curves, the ROC, and the two confusion matrices -- each on train
    and on dev.

    :param history: dict of lists (x, train_loss, val_loss) plus 'best_x'.
        The x axis is epochs for the frozen router and optimiser steps for
        the fine-tuned one; `x_label` names it. `y_label` names the loss on
        the first panel -- the classifiers train a cross-entropy, the gap
        regressor an MSE or a Huber, and an axis labelled for the wrong one
        is a figure that lies in a thesis.
    :param train/val: (y_true, p_semantic) produced by the RESTORED best
        model, not by the last epoch -- otherwise the panels would describe
        a checkpoint that was thrown away.

    Both splits are drawn on every panel on purpose. A single curve tells
    you how good the head is; the distance between the two tells you
    whether it is overfitting, which on a training set this small is the
    question that actually matters.

    matplotlib is imported here rather than at module level: evaluator.py
    imports this module just to unpickle a head, and should not need a
    plotting library to do it.
    """
    import matplotlib
    # Agg: no display under WSL, and no attempt to open a window on a
    # machine that is being used over ssh.
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve

    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    splits = [("train", train, "tab:blue"), ("dev", val, "tab:orange")]

    ax[0, 0].plot(history["x"], history["train_loss"], label="train", color="tab:blue")
    ax[0, 0].plot(history["x"], history["val_loss"], label="dev", color="tab:orange")
    if history.get("best_x"):
        ax[0, 0].axvline(history["best_x"], ls="--", c="grey", lw=1,
                         label=f"checkpoint ({x_label} {history['best_x']})")
    ax[0, 0].set_xlabel(x_label)
    ax[0, 0].set_ylabel(y_label)
    ax[0, 0].set_title("loss", fontsize=10)
    ax[0, 0].legend(fontsize=8)

    # Class 1 (semantic) as the positive class. AUC is symmetric, so this
    # choice does not affect the ROC panel.
    for name, (y, p), color in splits:
        fpr, tpr, _ = roc_curve(y, p)
        ax[0, 1].plot(fpr, tpr, color=color,
                      label=f"{name} AUC {roc_auc_score(y, p):.3f}")
    ax[0, 1].plot([0, 1], [0, 1], ls=":", c="grey", lw=1, label="caso")
    ax[0, 1].set_xlabel("FPR")
    ax[0, 1].set_ylabel("TPR")
    ax[0, 1].set_title("ROC (positivo = semantic)", fontsize=10)
    ax[0, 1].legend(fontsize=8)

    # The threshold here is the 0.5 of argmax, NOT whatever --tune-threshold
    # later writes into the artifact: these panels describe the classifier as
    # trained, and the tuned operating point is a separate decision reported
    # by the evaluator.
    for axis, (name, (y, p), _) in zip((ax[1, 0], ax[1, 1]), splits):
        _confusion_panel(axis, y, (np.asarray(p) >= 0.5).astype(int), name)

    if title:
        fig.suptitle(title, fontsize=10, family="monospace")
    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"  diagnostics written to {path}", flush=True)


def macro_f1(pred, y_true):
    """
    Unweighted mean of the per-class F1, computed from the counts.

    Written out rather than imported from sklearn because this module is
    imported by the evaluator just to unpickle a head, and it should stay
    free of heavy imports. Matches f1_score(average="macro",
    zero_division=0), including the convention that a class the model never
    predicts and that never occurs scores 0 rather than raising.

    Macro, not the binary default: f1_score's default reports the positive
    class alone, which here is "semantic" -- the majority class. A router
    that always answers semantic scores 0.733 on that and 0.367 on this one.
    """
    pred, y_true = np.asarray(pred), np.asarray(y_true)
    scores = []
    for c in (0, 1):
        tp = int(((pred == c) & (y_true == c)).sum())
        fp = int(((pred == c) & (y_true != c)).sum())
        fn = int(((pred != c) & (y_true == c)).sum())
        denom = 2 * tp + fp + fn
        if denom == 0:
            # The class occurs in neither the truth nor the predictions, so it
            # is not a label of this problem and is left out of the average --
            # which is what sklearn's macro does. Averaging it in as a zero
            # would score a perfect single-class prediction 0.5. On a
            # validation split of a few hundred routing queries both classes
            # always occur, so this only guards the degenerate case.
            continue
        scores.append(2 * tp / denom)
    return float(np.mean(scores)) if scores else 0.0


def router_ndcg(pred, ndcg_bm25, ndcg_semantic):
    """
    The router's own mean nDCG@10: each query scores the nDCG@10 of the
    system the router chose for it, and the figure is the plain mean over
    the queries. Class 0 is bm25, 1 is semantic.

        mean_i [ ndcg_bm25_i if pred_i == bm25 else ndcg_semantic_i ]

    Nothing is retrieved again -- both per-query columns are already in the
    labelled parquet -- and the result is exact rather than an estimate: the
    router picks one system wholesale, so its ranking IS that system's
    ranking, whose nDCG was already measured.
    """
    return float(np.where(np.asarray(pred) == 0,
                          np.asarray(ndcg_bm25, dtype=float),
                          np.asarray(ndcg_semantic, dtype=float)).mean())


def validation_metrics(pred, y_true, ndcg=None):
    """Per-epoch validation summary. Class 0 is bm25, 1 is semantic.

    :param ndcg: (ndcg_bm25, ndcg_semantic) per validation query, one array
        each. With it, `ndcg` is the router's mean nDCG@10 on the split; see
        router_ndcg.
    """
    pred = np.asarray(pred)
    y_true = np.asarray(y_true)
    routed = pred == 0
    n_routed = int(routed.sum())
    n_bm25 = int((y_true == 0).sum())
    tp = int((routed & (y_true == 0)).sum())
    return {
        "accuracy": float((pred == y_true).mean()),
        "routed": n_routed,
        "precision_bm25": tp / n_routed if n_routed else float("nan"),
        "recall_bm25": tp / n_bm25 if n_bm25 else float("nan"),
        "f1": macro_f1(pred, y_true),
        "ndcg": router_ndcg(pred, *ndcg) if ndcg is not None else float("nan"),
    }


class TorchMLPHead:
    """
    MLP classification head trained on the GPU.

    Exposes the subset of the scikit-learn API the router uses (fit /
    predict / predict_proba / classes_), so it drops straight into the same
    code paths as LogisticRegression -- including joblib persistence, which
    stores the weights on CPU so the artifact can be loaded on a machine
    without a GPU.

    sklearn's MLPClassifier was the obvious alternative but runs on CPU
    only: on ~500k x 384 embeddings that is tens of minutes, against well
    under a minute here. The whole embedding matrix fits in GPU memory
    (500k x 384 float32 is under 1 GB), so it is uploaded once instead of
    being streamed batch by batch.
    """

    def __init__(self, hidden_dim=256, epochs=100, batch_size=1024, lr=1e-3,
                 dropout=0.1, val_fraction=0.1, patience=5,
                 random_state=42, verbose=True, select_on="loss",
                 plot_path=None, loss="bce"):
        if select_on not in SELECT_ON:
            raise ValueError(f"select_on must be one of {SELECT_ON}, got {select_on!r}")
        if loss not in LOSSES:
            raise ValueError(f"loss must be one of {LOSSES}, got {loss!r}")
        # See LOSSES above. "weighted" needs the two per-query nDCG columns,
        # passed to fit() as train_ndcg (and eval_ndcg for the validation
        # split).
        self.loss = loss
        # "loss": keep the epoch with the lowest validation cross-entropy.
        # "ndcg": keep the epoch with the highest mean nDCG@10 of the router,
        # i.e. the quantity it is actually judged on. Needs eval_ndcg.
        self.select_on = select_on
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.dropout = dropout
        self.val_fraction = val_fraction
        self.patience = patience
        self.random_state = random_state
        self.verbose = verbose
        # Where fit() writes the diagnostics figure; None disables it.
        self.plot_path = plot_path
        self.model_ = None
        self.classes_ = None
        # Per-epoch losses, kept on the instance so the curve can be redrawn
        # (or exported to a CSV for the thesis) without retraining.
        self.history_ = None

    @property
    def device(self):
        return "cuda" if torch.cuda.is_available() else "cpu"

    def _build(self, in_dim, out_dim):
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden_dim, out_dim),
        )

    def fit(self, X, y, eval_set=None, eval_ndcg=None, train_ndcg=None,
            select=True):
        """
        :param select: False fits for exactly `epochs` epochs on ALL of X and
            keeps the FINAL state -- no validation split, no early stopping,
            no checkpoint, and eval_set ignored. This is the refit of a
            cross-validated protocol: there the number of epochs is itself a
            hyper-parameter, already chosen by the CV, so there is nothing
            left to select and therefore nothing to hold out. Selecting a
            checkpoint here would quietly reintroduce a fitted decision the
            protocol had deliberately moved upstream.
        :param eval_set: (X_val, y_val) to early-stop on, instead of a slice
            of the training data. This matters whenever the training set is
            small or deliberately skewed -- a run trained only on wide-margin
            queries would otherwise validate on wide-margin queries too, and
            stop according to a distribution it will never see at inference.
        :param eval_ndcg: (ndcg_bm25, ndcg_semantic) for the eval_set
            queries, one array each. Required by select_on="ndcg", which
            scores each validation by the nDCG@10 of the system the router
            picked per query, and by loss="weighted", which weights the
            validation loss the same way as the training one.
        :param train_ndcg: the same pair for the TRAINING queries. Required
            by loss="weighted". When no eval_set is given it is split along
            with X and y, so the internal validation slice gets its own
            weights.
        """
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)
        # Classes are always {0, 1} = {bm25, semantic}, stated rather than
        # inferred from y so a batch holding one class only still produces
        # a two-column predict_proba.
        self.classes_ = np.array([0, 1])

        def as_pair(p):
            """(ndcg_bm25, ndcg_semantic) as two float arrays, or None."""
            return None if p is None else (np.asarray(p[0], dtype=np.float64),
                                           np.asarray(p[1], dtype=np.float64))

        if self.loss == "weighted" and train_ndcg is None:
            raise ValueError(
                "loss='weighted' needs train_ndcg, the (ndcg_bm25, "
                "ndcg_semantic) pair per training query; pass it to fit()")
        train_ndcg = as_pair(train_ndcg)
        eval_ndcg = as_pair(eval_ndcg)

        if not select:
            X_train, y_train = X, y
            ndcg_train = train_ndcg
            X_val = y_val = ndcg_val = None
        elif eval_set is not None:
            X_train, y_train = X, y
            ndcg_train = train_ndcg
            X_val = np.asarray(eval_set[0], dtype=np.float32)
            y_val = np.asarray(eval_set[1]).astype(np.int64)
            ndcg_val = eval_ndcg
        else:
            # Held-out split for early stopping: with labels as noisy as
            # these, an MLP has enough capacity to start memorising noise.
            order = rng.permutation(len(X))
            n_val = max(1, int(len(X) * self.val_fraction))
            val_idx, train_idx = order[:n_val], order[n_val:]
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]
            # The nDCG columns follow the same split, otherwise the weights
            # would be paired with the wrong queries.
            ndcg_train = (None if train_ndcg is None
                          else tuple(a[train_idx] for a in train_ndcg))
            ndcg_val = (None if train_ndcg is None
                        else tuple(a[val_idx] for a in train_ndcg))
            if eval_ndcg is None:
                eval_ndcg = ndcg_val

        # "loss" is minimised, the other two are maximised. Both maximised
        # criteria take the maximum over every validation of the run, so both
        # get the SMOOTH_WINDOW moving average; the loss does not, being
        # already an average over every validation query.
        select_key = self.select_on if self.select_on != "loss" else None
        if not select:
            select_key = None
        elif select_key == "ndcg" and eval_ndcg is None:
            print("  select_on='ndcg' needs eval_ndcg; falling back to the loss",
                  flush=True)
            select_key = None
        seen = []               # for the moving average, see SMOOTH_WINDOW

        device = self.device
        Xt = torch.from_numpy(X_train).to(device)
        yt = torch.from_numpy(y_train).to(device)
        # None under select=False: every later branch keys off Xv, so the
        # absence of a validation split is expressed once, here.
        Xv = None if X_val is None else torch.from_numpy(X_val).to(device)
        yv = None if y_val is None else torch.from_numpy(y_val).to(device)

        self.model_ = self._build(X.shape[1], 2).to(device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

        if self.loss == "weighted":
            per_example = torch.nn.CrossEntropyLoss(reduction="none")
            wt = torch.from_numpy(gap_weights(ndcg_train[0] - ndcg_train[1])).to(device)
            if ndcg_val is None:
                # Without the validation columns the two losses would be on
                # different scales, and early stopping would compare a
                # weighted training objective against an unweighted
                # validation one. Silent under select=False, where there is
                # no validation loss to be on the wrong scale.
                if select:
                    print("  loss='weighted' but the eval set has no nDCG columns: "
                          "the validation loss stays unweighted", flush=True)
                wv = None
            else:
                wv = torch.from_numpy(gap_weights(ndcg_val[0] - ndcg_val[1])).to(device)

            def loss_fn(logits, target, w=None):
                raw = per_example(logits, target)
                return raw.mean() if w is None else (raw * w).mean()
        else:
            plain = torch.nn.CrossEntropyLoss()
            wt = wv = None

            def loss_fn(logits, target, w=None):
                return plain(logits, target)

        # One "higher is better" score whichever criterion is in use, so the
        # early-stopping bookkeeping has a single form.
        best_score, best_state, bad_epochs = -float("inf"), None, 0
        # "x" rather than "epoch": plot_diagnostics is shared with the
        # fine-tuned router, whose curve is indexed by optimiser step.
        history = {"x": [], "train_loss": [], "val_loss": [], "best_x": None,
                   # One entry per optimiser step: the minibatch loss the
                   # gradient was computed from. "epoch_end_step" maps
                   # epochs onto that axis (steps completed by the end of
                   # each epoch), so a checkpoint chosen per epoch can be
                   # placed on the per-step curve exactly.
                   "step_loss": [], "epoch_end_step": []}
        order_t = torch.arange(len(Xt), device=device)
        for epoch in range(self.epochs):
            self.model_.train()
            perm = order_t[torch.randperm(len(order_t), device=device)]
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx],
                               None if wt is None else wt[idx])
                loss.backward()
                optimizer.step()
                history["step_loss"].append(loss.item())

            self.model_.eval()
            with torch.no_grad():
                # The training loss re-measured in eval mode (dropout off) on
                # the whole training set. The running average of the minibatch
                # losses would NOT be comparable to val_loss: it is computed
                # with dropout active and while the weights are still moving.
                train_loss = loss_fn(self.model_(Xt), yt, wt).item()
                if Xv is None:
                    val_loss, stats = float("nan"), None
                else:
                    logits = self.model_(Xv)
                    val_loss = loss_fn(logits, yv, wv).item()
                    pred = logits.argmax(dim=1).cpu().numpy()
                    stats = validation_metrics(pred, y_val, eval_ndcg)
            if select_key is not None:
                seen.append(stats[select_key])
            history["x"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["epoch_end_step"].append(len(history["step_loss"]))

            if self.verbose and stats is None:
                print(f"  epoch {epoch + 1:3d}  train_loss {train_loss:.4f}  "
                      f"(refit: no validation, final state kept)", flush=True)
            elif self.verbose:
                print(f"  epoch {epoch + 1:3d}  train_loss {train_loss:.4f}  "
                      f"val_loss {val_loss:.4f}  "
                      f"acc {stats['accuracy']:.3f}  routed {stats['routed']:>5}  "
                      f"P(bm25) {stats['precision_bm25']:.3f}  "
                      f"R(bm25) {stats['recall_bm25']:.3f}  "
                      f"f1 {stats['f1']:.3f}  "
                      f"ndcg {stats['ndcg']:.4f}", flush=True)

            if Xv is None:
                # No selection: the run always completes `epochs` epochs and
                # the state it ends on IS the model.
                continue

            # The score is the mean of the last SMOOTH_WINDOW validations,
            # while the checkpoint kept is the model at the LAST of them.
            # Adjacent checkpoints differ little, which is the assumption the
            # smoothing rests on in the first place.
            score = (float(np.mean(seen[-SMOOTH_WINDOW:])) if select_key
                     else -val_loss)
            if score > best_score + 1e-4:
                best_score, bad_epochs = score, 0
                history["best_x"] = epoch + 1
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"  early stop at epoch {epoch + 1}", flush=True)
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.history_ = history

        if self.plot_path and X_val is not None:
            # Predictions from the RESTORED checkpoint, so every panel
            # describes the head that actually gets saved. Skipped under
            # select=False: three of the four panels are about a validation
            # split that does not exist there.
            plot_diagnostics(
                history,
                train=(y_train, self.predict_proba(X_train)[:, 1]),
                val=(y_val, self.predict_proba(X_val)[:, 1]),
                path=self.plot_path,
                title=self._plot_title())
        return self

    def _plot_title(self):
        """Overridden by the subclasses, so a figure never describes a head
        of a different shape than the one that produced it."""
        return (f"MLP head  loss={self.loss} hidden={self.hidden_dim} "
                f"bs={self.batch_size} lr={self.lr} "
                f"dropout={self.dropout} select_on={self.select_on}")

    def predict_proba(self, X):
        """(n, 2), the shape sklearn's classifiers return."""
        X = np.asarray(X, dtype=np.float32)
        device = self.device
        self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(X), 8192):
                batch = torch.from_numpy(X[start:start + 8192]).to(device)
                out.append(torch.softmax(self.model_(batch), dim=1).cpu().numpy())
        return np.vstack(out)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]

    # joblib/pickle support: keep the weights on CPU so the saved head can
    # be loaded anywhere, and never pickle live CUDA tensors.
    def __getstate__(self):
        state = self.__dict__.copy()
        if self.model_ is not None:
            state["model_"] = {k: v.cpu() for k, v in self.model_.state_dict().items()}
            state["_arch"] = (self.model_[0].in_features, self.model_[-1].out_features)
        return state

    def __setstate__(self, state):
        arch = state.pop("_arch", None)
        weights = state.pop("model_", None)
        # Before _build(): a subclass's _build reads its own hyper-parameters
        # off self (n_centers, for the RBF head), and they arrive here.
        self.__dict__.update(state)
        self.model_ = None
        if arch is not None and weights is not None:
            self.model_ = self._build(*arch)
            self.model_.load_state_dict(weights)


class RBFLayer(torch.nn.Module):
    """
    Radial basis units on the unit sphere: one activation per learned centre,
    exp(-gamma * ||x_hat - c_hat||^2), highest for the queries nearest that
    centre.

    Ported from neural_routing_reg.RBFHead, which built it for the gap
    regressor. Same construction, same gamma initialisation; only the
    consumer differs, so the two routers' "rbf" means the same thing.

    Both x and the centres are L2-normalised first. Without that, gamma has
    to absorb the embedding's scale and its initial value means nothing;
    on the sphere the squared distance is bounded in [0, 4] and a gamma
    chosen once is meaningful for any encoder.

    gamma is learned per centre (as its log, so it stays positive) because
    the right width is not knowable in advance and certainly not uniform.
    Its INITIAL value is not arbitrary though. Even on the sphere the
    squared distances concentrate: in a few hundred dimensions they sit in
    roughly [1.7, 2.3] rather than spanning [0, 4]. The spread of
    exp(-g*d2) across queries goes like g*exp(-g*E[d2])*sd(d2), and E[d2]
    is about 2, so it peaks at g = 0.5. Starting at g = 1 already halves
    the differentiation between queries; by g = 4 every unit fires
    identically and the head is a constant.

    in_features is stored because TorchMLPHead.__getstate__ reads it off the
    first module to record the architecture for pickling.
    """

    INIT_LOG_GAMMA = -0.693      # log(0.5)

    def __init__(self, in_features, n_centers=64, dropout=0.1):
        super().__init__()
        self.in_features = in_features
        self.centers = torch.nn.Parameter(torch.randn(n_centers, in_features))
        self.log_gamma = torch.nn.Parameter(
            torch.full((n_centers,), self.INIT_LOG_GAMMA))
        self.dropout = torch.nn.Dropout(dropout)

    def forward(self, x):
        x = torch.nn.functional.normalize(x, dim=-1)
        c = torch.nn.functional.normalize(self.centers, dim=-1)
        d2 = (2.0 - 2.0 * (x @ c.t())).clamp_min(0.0)
        return self.dropout(torch.exp(-self.log_gamma.exp() * d2))


class TorchRBFHead(TorchMLPHead):
    """
    The same head as TorchMLPHead with its hidden layer replaced by
    RBFLayer: localised units around learned prototypes instead of
    hyperplanes.

    Everything else is inherited unchanged -- the training loop, both
    losses, every select_on criterion, predict_proba, the diagnostics figure
    and the joblib round-trip -- so a run with --head rbf differs from one
    with --head mlp in the shape of the head and in nothing else, which is
    what makes the comparison mean something.

    Why here rather than in the fine-tuned router: an RBF's advantage is an
    inductive bias for decision regions that are local rather than
    half-spaces, and that only pays when the representation is FIXED. With
    the encoder unfrozen the encoder reshapes the space to suit whatever
    head sits on it, and the two converge. The frozen probe is also cheap
    enough to run over many seeds, which at this effect size is the only way
    to tell a real difference from a lucky initialisation.
    """

    def __init__(self, n_centers=64, **kwargs):
        super().__init__(**kwargs)
        # hidden_dim is inherited and unused: the width of this head is
        # n_centers. Left in place rather than removed so the constructor
        # still accepts the same kwargs dict the CLI builds for either head.
        self.n_centers = n_centers

    def _build(self, in_dim, out_dim):
        return torch.nn.Sequential(
            RBFLayer(in_dim, self.n_centers, self.dropout),
            torch.nn.Linear(self.n_centers, out_dim),
        )

    def _plot_title(self):
        return (f"RBF head  loss={self.loss} centres={self.n_centers} "
                f"bs={self.batch_size} lr={self.lr} "
                f"dropout={self.dropout} select_on={self.select_on}")


class TorchMLPRegressor(TorchMLPHead):
    """
    The same frozen-embedding MLP as TorchMLPHead with a single linear output
    and a regression objective: the target is the per-query
    gap = ndcg_bm25 - ndcg_semantic, in nDCG units.

    Why a regressor at all. The router's nDCG is

        mean(ndcg_semantic) + mean( gap * 1[diverted to bm25] )

    so the first term is a constant of the dataset and the only thing the
    model controls is the second -- a sum over the DIVERTED queries alone.
    The regret of a wrong decision is |gap|, and zero on a near-tie. A
    classifier trained on the sign counts a query worth 0.001 the same as one
    worth 0.4, which is the measured failure mode of the ones in this repo:
    label accuracy above chance, no nDCG. Estimating the magnitude puts the
    queries in the order that decision is worth, which is all a threshold
    needs.

    What this does NOT fix, and should not be expected to: once a threshold
    is tuned, only the ORDERING of the predictions matters, so this is a
    classifier with a tuned threshold in different clothes. The gain, if
    there is one, comes from the ordering being learned under a cost-aware
    objective -- the same thing heads.LOSSES' "weighted" buys for the
    classifier, by a different route.

    Everything outside the loop is inherited unchanged -- the joblib
    round-trip, the diagnostics figure, the scikit-learn-shaped API the
    evaluator and the ensemble routers call -- so this differs from the
    classifier in the target and in nothing else.

    predict_proba returns a fixed monotone squashing of the predicted gap and
    is NOT a calibrated probability. It exists so every downstream path that
    expects a classifier (route_batch, the threshold search, the sweeps)
    keeps working unchanged: the squashing is strictly decreasing in the gap,
    so a threshold on "P(semantic)" is in one-to-one correspondence with a
    threshold on the gap and the search finds the same operating point. Use
    predict_gap when the value itself matters.
    """

    def __init__(self, loss="mse", huber_delta=0.15, gap_scale=0.1, **kwargs):
        """
        :param gap_scale: width of the logistic that maps the predicted gap
            onto the (0, 1) score predict_proba reports. It is a display and
            plumbing constant only: any positive value gives the same
            ordering and therefore the same tuned operating point.
        """
        if loss not in REG_LOSSES:
            raise ValueError(f"loss must be one of {REG_LOSSES}, got {loss!r}")
        # The parent validates its own LOSSES, so it is constructed with the
        # default and the regression objective is set afterwards.
        super().__init__(**kwargs)
        self.loss = loss
        self.huber_delta = huber_delta
        self.gap_scale = gap_scale

    def _build(self, in_dim, out_dim=1):
        # out_dim is ignored -- a regressor emits one scalar. Keeping it in
        # the signature is what lets __setstate__, which calls
        # _build(in_features, out_features), stay inherited.
        return torch.nn.Sequential(
            torch.nn.Linear(in_dim, self.hidden_dim),
            torch.nn.ReLU(),
            torch.nn.Dropout(self.dropout),
            torch.nn.Linear(self.hidden_dim, 1),
        )

    def fit(self, X, y, eval_set=None, eval_ndcg=None, train_ndcg=None,
            select=True):
        """
        :param select: False fits for exactly `epochs` epochs on ALL of X and
            keeps the FINAL state, with no validation split and no early
            stopping -- the refit of a cross-validated protocol, where the
            epoch count is a hyper-parameter the CV has already fixed. Only
            train_ndcg is required then.
        :param y: encoded labels. NOT the target -- the target is the gap.
            They are kept so the per-epoch line and the diagnostics report
            the same classification summary the classifier reports.
        :param train_ndcg: (ndcg_bm25, ndcg_semantic) per training query.
            This is where the target comes from, so it is required.
        :param eval_set: (X, y) of the split the loss is watched on, and
            :param eval_ndcg: its two nDCG columns. Both required: there is
            no internal val_fraction path here, because the point of the
            protocol this head was written for is that the split which
            selects the checkpoint is carved out of the TRAINING set and
            passed in by name, leaving the dev set to the threshold alone.
        """
        if train_ndcg is None:
            raise ValueError("the regression target is ndcg_bm25 - ndcg_semantic; "
                             "pass train_ndcg=(ndcg_bm25, ndcg_semantic)")
        if select and (eval_set is None or eval_ndcg is None):
            raise ValueError("pass eval_set and eval_ndcg: the loss is measured "
                             "there and it is what decides which checkpoint is kept")

        torch.manual_seed(self.random_state)
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)
        self.classes_ = np.array([0, 1])

        gap_tr = (np.asarray(train_ndcg[0], dtype=np.float64)
                  - np.asarray(train_ndcg[1], dtype=np.float64)).astype(np.float32)
        has_val = eval_set is not None and eval_ndcg is not None
        X_val = np.asarray(eval_set[0], dtype=np.float32) if has_val else None
        y_val = np.asarray(eval_set[1]).astype(np.int64) if has_val else None
        gap_va = ((np.asarray(eval_ndcg[0], dtype=np.float64)
                   - np.asarray(eval_ndcg[1], dtype=np.float64)).astype(np.float32)
                  if has_val else None)

        device = self.device
        Xt = torch.from_numpy(X).to(device)
        gt = torch.from_numpy(gap_tr).to(device)
        Xv = None if X_val is None else torch.from_numpy(X_val).to(device)
        gv = None if gap_va is None else torch.from_numpy(gap_va).to(device)

        self.model_ = self._build(X.shape[1]).to(device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)
        loss_fn = (torch.nn.MSELoss() if self.loss == "mse"
                   else torch.nn.HuberLoss(delta=self.huber_delta))

        select_key = self.select_on if self.select_on != "loss" else None
        if not select:
            select_key = None
        seen = []
        best_score, best_state, bad_epochs = -float("inf"), None, 0
        history = {"x": [], "train_loss": [], "val_loss": [], "best_x": None,
                   # One entry per optimiser step: the minibatch loss the
                   # gradient was computed from. "epoch_end_step" maps
                   # epochs onto that axis (steps completed by the end of
                   # each epoch), so a checkpoint chosen per epoch can be
                   # placed on the per-step curve exactly.
                   "step_loss": [], "epoch_end_step": []}
        order_t = torch.arange(len(Xt), device=device)

        for epoch in range(self.epochs):
            self.model_.train()
            perm = order_t[torch.randperm(len(order_t), device=device)]
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]).squeeze(-1), gt[idx])
                loss.backward()
                optimizer.step()
                history["step_loss"].append(loss.item())

            self.model_.eval()
            with torch.no_grad():
                # Re-measured with dropout off, for the same reason the
                # classifier re-measures it: the running average of the
                # minibatch losses is not comparable to the validation one.
                train_loss = loss_fn(self.model_(Xt).squeeze(-1), gt).item()
                if Xv is None:
                    val_loss, pred_va, stats = float("nan"), None, None
                else:
                    pred_va = self.model_(Xv).squeeze(-1)
                    val_loss = loss_fn(pred_va, gv).item()
                    pred_va = pred_va.cpu().numpy()
                    # Reported at gap > 0: the theoretical optimum for an
                    # unbiased estimator, and the operating point BEFORE any
                    # tuning. The threshold that ships is chosen afterwards,
                    # on a different split, and is not this one.
                    stats = validation_metrics(np.where(pred_va > 0, 0, 1),
                                               y_val, eval_ndcg)
            if select_key is not None:
                seen.append(stats[select_key])
            history["x"].append(epoch + 1)
            history["train_loss"].append(train_loss)
            history["val_loss"].append(val_loss)
            history["epoch_end_step"].append(len(history["step_loss"]))

            if self.verbose and stats is None:
                print(f"  epoch {epoch + 1:3d}  train_{self.loss} {train_loss:.5f}  "
                      f"(refit: no validation, final state kept)", flush=True)
            elif self.verbose:
                print(f"  epoch {epoch + 1:3d}  train_{self.loss} {train_loss:.5f}  "
                      f"eval_{self.loss} {val_loss:.5f}  "
                      f"MAE {np.abs(pred_va - gap_va).mean():.4f}  "
                      f"pred in [{pred_va.min():+.3f}, {pred_va.max():+.3f}]  "
                      f"routed {stats['routed']:>4}  "
                      f"f1 {stats['f1']:.3f}  ndcg {stats['ndcg']:.4f}", flush=True)

            if Xv is None:
                # No selection: the state the run ends on IS the model.
                continue

            score = (float(np.mean(seen[-SMOOTH_WINDOW:])) if select_key
                     else -val_loss)
            if score > best_score + 1e-6:
                best_score, bad_epochs = score, 0
                history["best_x"] = epoch + 1
                best_state = {k: v.detach().clone()
                              for k, v in self.model_.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"  early stop at epoch {epoch + 1}", flush=True)
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.history_ = history

        if self.plot_path and X_val is not None:
            # The squashed score, so the shared 2x2 figure reads exactly as it
            # does for the classifier: a ROC on a score whose high end is
            # bm25, and a confusion matrix at the 0.5 that corresponds to a
            # predicted gap of zero. Skipped under select=False, which has no
            # validation split for three of the four panels.
            plot_diagnostics(
                history,
                train=(y, self.predict_proba(X)[:, 1]),
                val=(y_val, self.predict_proba(X_val)[:, 1]),
                path=self.plot_path, title=self._plot_title(),
                y_label="MSE" if self.loss == "mse" else "Huber")
        return self

    def _plot_title(self):
        return (f"MLP regressor  loss={self.loss} hidden={self.hidden_dim} "
                f"bs={self.batch_size} lr={self.lr} "
                f"dropout={self.dropout} select_on={self.select_on}")

    def predict_gap(self, X):
        """The predicted ndcg_bm25 - ndcg_semantic, in nDCG units. This is the
        model's actual output; everything else here is derived from it."""
        X = np.asarray(X, dtype=np.float32)
        device = self.device
        self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(X), 8192):
                batch = torch.from_numpy(X[start:start + 8192]).to(device)
                out.append(self.model_(batch).squeeze(-1).cpu().numpy())
        return np.concatenate(out)

    def predict_proba(self, X):
        """(n, 2) shaped like a classifier's, column 1 strictly decreasing in
        the predicted gap. Not a probability -- see the class docstring."""
        gap = self.predict_gap(X)
        p_bm25 = 1.0 / (1.0 + np.exp(-gap / self.gap_scale))
        return np.column_stack([p_bm25, 1.0 - p_bm25])


class LogisticRoutingHead:
    """
    The artifact: PCA (or identity) plus a linear decision rule, with the
    scikit-learn surface the rest of the repo expects from a head.

    Self-contained on purpose -- the projection travels inside the pickle, so
    reloading the head needs neither the training embeddings nor the run that
    produced it.

    It lives HERE and not in routing/nsga_routing.py for the reason in this
    module's docstring. The training script is run with
    `python -m routing.nsga_routing`, which names that module __main__, so a
    class defined there is pickled as __main__.LogisticRoutingHead -- and the
    evaluator, itself running as __main__, then fails to find it. That is not
    hypothetical: it is how the first artifact of this head was written.

    `decision_threshold_` is 0.5 and stays there: for a linear rule the
    intercept IS the threshold, and NSGA-II set it. The attribute exists only
    so the one the other routers read off a head is not missing here.
    """

    def __init__(self, w, b, pca=None):
        self.w = np.asarray(w, dtype=np.float64)
        self.b = float(b)
        self.pca = pca
        self.classes_ = np.array([0, 1])
        self.decision_threshold_ = 0.5

    def project(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X if self.pca is None else self.pca.transform(X)

    def decision_score(self, X):
        """w . z + b. Positive means semantic, which is class 1."""
        return self.project(X) @ self.w + self.b

    def predict_proba(self, X):
        """(n, 2) = [P(bm25), P(semantic)], the shape the evaluator and the
        ensemble routers expect. A logistic probability, since the rule is a
        logistic one -- but calibrated by nothing: NSGA-II optimised the
        decisions, not the likelihood, so read the ORDER and the sign, never
        the value."""
        p_sem = 1.0 / (1.0 + np.exp(-np.clip(self.decision_score(X), -30, 30)))
        return np.column_stack([1.0 - p_sem, p_sem])

    def predict(self, X):
        return np.where(self.decision_score(X) >= 0, 1, 0)
