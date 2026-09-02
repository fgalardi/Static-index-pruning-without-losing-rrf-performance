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
                 random_state=42, verbose=True, target="hard"):
        # "hard": 2 logits + cross-entropy over classes.
        # "soft": 1 logit + BCE against a continuous target in [0, 1].
        # The external API is identical either way, so nothing downstream
        # needs to know which one is in use.
        self.target = target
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

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        rng = np.random.default_rng(self.random_state)

        soft = self.target == "soft"
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y).astype(np.float32 if soft else np.int64)
        # Classes are always {0, 1} = {bm25, semantic}; with soft targets
        # they aren't present in y, so don't infer them from it.
        self.classes_ = np.array([0, 1])

        # Held-out split for early stopping: with labels as noisy as these,
        # an MLP has enough capacity to start memorising noise.
        order = rng.permutation(len(X))
        n_val = max(1, int(len(X) * self.val_fraction))
        val_idx, train_idx = order[:n_val], order[n_val:]

        device = self.device
        Xt = torch.from_numpy(X).to(device)
        yt = torch.from_numpy(y).to(device)
        train_idx_t = torch.from_numpy(train_idx).to(device)
        val_idx_t = torch.from_numpy(val_idx).to(device)

        self.model_ = self._build(X.shape[1], 1 if soft else 2).to(device)
        optimizer = torch.optim.Adam(self.model_.parameters(), lr=self.lr)

        base_loss = torch.nn.BCEWithLogitsLoss() if soft else torch.nn.CrossEntropyLoss()

        def loss_fn(logits, target):
            return base_loss(logits.squeeze(1), target) if soft else base_loss(logits, target)

        best_loss, best_state, bad_epochs = float("inf"), None, 0
        for epoch in range(self.epochs):
            self.model_.train()
            perm = train_idx_t[torch.randperm(len(train_idx_t), device=device)]
            for start in range(0, len(perm), self.batch_size):
                idx = perm[start:start + self.batch_size]
                optimizer.zero_grad()
                loss = loss_fn(self.model_(Xt[idx]), yt[idx])
                loss.backward()
                optimizer.step()

            self.model_.eval()
            with torch.no_grad():
                val_loss = loss_fn(self.model_(Xt[val_idx_t]), yt[val_idx_t]).item()
            if self.verbose:
                print(f"  epoch {epoch + 1:3d}  val_loss {val_loss:.4f}", flush=True)

            if val_loss < best_loss - 1e-4:
                best_loss, bad_epochs = val_loss, 0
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
        """Always (n, 2), whatever the target mode, so callers don't care."""
        X = np.asarray(X, dtype=np.float32)
        device = self.device
        self.model_.to(device).eval()
        out = []
        with torch.no_grad():
            for start in range(0, len(X), 8192):
                batch = torch.from_numpy(X[start:start + 8192]).to(device)
                logits = self.model_(batch)
                if self.target == "soft":
                    p = torch.sigmoid(logits).squeeze(1).cpu().numpy()
                    out.append(np.column_stack([1.0 - p, p]))
                else:
                    out.append(torch.softmax(logits, dim=1).cpu().numpy())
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
