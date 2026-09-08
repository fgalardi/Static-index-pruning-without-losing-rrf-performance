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
import numpy as np
import torch

# Selection criteria for the checkpoint kept by early stopping.
SELECT_ON = ("loss", "gain")


def validation_metrics(pred, y_true, gap=None):
    """Per-epoch validation summary. Class 0 is bm25, 1 is semantic.

    :param gap: ndcg_bm25 - ndcg_semantic per validation query. When given,
        `gain` is the nDCG this router wins over always-semantic, per query.
        Every query left with the dense retriever contributes nothing -- the
        baseline would send it there anyway -- so only the ones diverted to
        BM25 count, each for its own gap. That makes `gain` the objective
        itself rather than a proxy for it, which is why it is worth
        selecting on.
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
        "gain": float(np.asarray(gap, dtype=float)[routed].sum() / len(pred))
                if gap is not None else float("nan"),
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
                 random_state=42, verbose=True, select_on="loss"):
        if select_on not in SELECT_ON:
            raise ValueError(f"select_on must be one of {SELECT_ON}, got {select_on!r}")
        # "loss": keep the epoch with the lowest validation cross-entropy.
        # "gain": keep the epoch with the highest routing gain, i.e. the
        # quantity the router is actually judged on. Needs eval_gap.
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
        self.model_ = None
        self.classes_ = None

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

    def fit(self, X, y, eval_set=None, eval_gap=None):
        """
        :param eval_set: (X_val, y_val) to early-stop on, instead of a slice
            of the training data. This matters whenever the training set is
            small or deliberately skewed -- a run trained only on high-gap
            queries would otherwise validate on high-gap queries too, and
            stop according to a distribution it will never see at inference.
        :param eval_gap: ndcg_bm25 - ndcg_semantic for the eval_set queries.
            Required by select_on="gain".
        """
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.int64)
        # Classes are always {0, 1} = {bm25, semantic}, stated rather than
        # inferred from y so a batch holding one class only still produces
        # a two-column predict_proba.
        self.classes_ = np.array([0, 1])

        if eval_set is not None:
            X_train, y_train = X, y
            X_val = np.asarray(eval_set[0], dtype=np.float32)
            y_val = np.asarray(eval_set[1]).astype(np.int64)
        else:
            # Held-out split for early stopping: with labels as noisy as
            # these, an MLP has enough capacity to start memorising noise.
            order = rng.permutation(len(X))
            n_val = max(1, int(len(X) * self.val_fraction))
            val_idx, train_idx = order[:n_val], order[n_val:]
            X_train, y_train = X[train_idx], y[train_idx]
            X_val, y_val = X[val_idx], y[val_idx]

        select_gain = self.select_on == "gain"
        if select_gain and eval_gap is None:
            print("  select_on='gain' needs eval_gap; falling back to the loss",
                  flush=True)
            select_gain = False

        device = self.device
        Xt = torch.from_numpy(X_train).to(device)
        yt = torch.from_numpy(y_train).to(device)
        Xv = torch.from_numpy(X_val).to(device)
        yv = torch.from_numpy(y_val).to(device)

        self.model_ = self._build(X.shape[1], 2).to(device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

        loss_fn = torch.nn.CrossEntropyLoss()

        # One "higher is better" score whichever criterion is in use, so the
        # early-stopping bookkeeping has a single form.
        best_score, best_state, bad_epochs = -float("inf"), None, 0
        order_t = torch.arange(len(Xt), device=device)
        for epoch in range(self.epochs):
            self.model_.train()
            perm = order_t[torch.randperm(len(order_t), device=device)]
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                logits = self.model_(Xv)
                val_loss = loss_fn(logits, yv).item()
                pred = logits.argmax(dim=1).cpu().numpy()
            stats = validation_metrics(pred, y_val, eval_gap)

            if self.verbose:
                print(f"  epoch {epoch + 1:3d}  val_loss {val_loss:.4f}  "
                      f"acc {stats['accuracy']:.3f}  routed {stats['routed']:>5}  "
                      f"P(bm25) {stats['precision_bm25']:.3f}  "
                      f"R(bm25) {stats['recall_bm25']:.3f}  "
                      f"gain {stats['gain']:+.4f}", flush=True)

            score = stats["gain"] if select_gain else -val_loss
            if score > best_score + 1e-4:
                best_score, bad_epochs = score, 0
                best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    if self.verbose:
                        print(f"  early stop at epoch {epoch + 1}", flush=True)
                    break

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        return self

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
        self.__dict__.update(state)
        self.model_ = None
        if arch is not None and weights is not None:
            self.model_ = self._build(*arch)
            self.model_.load_state_dict(weights)
