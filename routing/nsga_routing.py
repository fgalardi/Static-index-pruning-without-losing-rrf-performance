"""
Router: frozen MiniLM + logistic regression whose weights are searched by
NSGA-II (pymoo) on the two metrics directly.

Why this exists. Every other router in this repo trains on a SURROGATE -- a
cross-entropy or a squared error -- and is then judged on macro F1 and
nDCG@10. The surrogate is differentiable, the metrics are not, and the gap
between them is the standing complaint: raising the macro F1 does not raise
the nDCG, because F1 counts queries while the router's nDCG weights them by
what the decision was worth. This file removes the surrogate. The weights are
optimised on the two metrics themselves, so whatever it finds cannot be
blamed on the wrong loss.

The decision rule is the same linear one the `logreg` head already uses:

    score = w . z + b,    semantic iff score >= 0

with `z` the query embedding, optionally reduced by a PCA fitted without
labels. Note that b IS the decision threshold: score >= 0 is the same rule as
w.z >= -b, so there is nothing to tune afterwards. Unlike the other routers
this one has no calibration stage -- the search sets the operating point
itself, which is the point of optimising the metrics directly.

Requires pymoo (`pip install pymoo`); NSGA-II, its operators and the
hypervolume indicator all come from there.

Three things to know before reading any output.

THE SEARCH SPACE MUST BE SMALL. A logistic head on raw MiniLM is 385
parameters. A population of N individuals spans an affine subspace of
dimension at most N-1, so 100 individuals explore 99 directions out of 385 --
and recombination can never leave that subspace. --pca reduces the input
first, with a projection fitted WITHOUT labels, so the head is 17 parameters
instead of 385 and the population can actually cover it. --pca 0 keeps the
raw 384 dimensions and prints a warning; it is there to be reported as a
control, not because it works.

THE FITNESS SET IS CONSUMED. With --fitness dev (the default, and what was
asked for) the dev queries are what the weights are fitted on: thousands of
evaluations are thousands of decisions taken on those few hundred queries.
Dev is therefore NOT a held-out set for this router, and the test set is the
only clean split left -- look at it once. --fitness train-cv instead averages
the two objectives over k stratified folds of the training set, which both
divides the noise by sqrt(k) and leaves dev free; it is the more defensible
protocol and costs nothing here, since one evaluation is a matrix product.

THE FRONT WILL CONTAIN NOISE. Re-training the same configuration moves the
dev nDCG by about 0.0034 on this data, and the maximum of E noisy evaluations
drifts upward like sd*sqrt(2 ln E): about 0.013 at a thousand evaluations,
0.015 at ten thousand. The run prints that number for the budget actually
used. The honest way to read the front is against it, and against the
--shuffle-labels control, which runs the identical search on permuted labels:
if that front looks like the real one, the real one is noise, and you have
shown it rather than suspected it.

Usage:
    python -m routing.nsga_routing --dev ./labeled_queries_dev.parquet
    python -m routing.nsga_routing --dev ... --pca 8 --pop 120 --gen 300
    python -m routing.nsga_routing --dev ... --fitness train-cv --folds 5
    python -m routing.nsga_routing --dev ... --shuffle-labels   # il controllo
"""
import argparse
import hashlib
import math
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyterrier as pt
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
# pymoo is NOT imported here. It is needed to SEARCH, never to ROUTE: the
# evaluator imports this module to build the router, and joblib imports it to
# unpickle LogisticRoutingHead. Neither should require the optimiser that
# produced the weights, so it is imported inside search() alone.

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import ID2LABEL, encode_labels
# The same two metric functions every other system in the repo is scored with.
# Imported rather than reimplemented on purpose: an objective differing in the
# fourth decimal from what the evaluator reports would make this router
# incomparable with the others, which is the only reason it exists.
from routing.heads import macro_f1, router_ndcg
# In heads.py, not here, so pickle records it under an importable path: see
# its docstring for the __main__ trap this file walked into.
from routing.heads import LogisticRoutingHead
from routing.neural_routing import EMBEDDERS, stratified_folds

HEADS_DIR = Path("./artifacts/heads")
FRONTS_DIR = Path("./artifacts/fronts")
EMBEDDINGS_DIR = Path("./artifacts/embeddings")

# Where the fitness is measured. "dev" is what the experiment was specified
# as; "train-cv" averages over folds of the training set and leaves dev
# untouched. See the module docstring.
FITNESS_SETS = ("dev", "train-cv")

# Which point of the Pareto front ends up in the artifact. The front itself is
# always written to CSV, so this only decides the single rule that ships.
#   ndcg  -- the objective the thesis reports
#   f1    -- the classification criterion, for the contrast
#   knee  -- the point furthest from the chord joining the two extremes, i.e.
#            the best trade-off in the geometric sense
SELECT = ("ndcg", "f1", "knee")

# Reference point for the hypervolume. Both objectives are NEGATED metrics, so
# they live in [-1, 0] and (0, 0) is dominated by every feasible point, which
# is what an HV reference has to be. The indicator is only used as a
# convergence curve: if it keeps climbing smoothly to the last generation,
# with a signal as weak as this one, the search is most likely climbing noise.
HV_REF = np.array([0.0, 0.0])


class NsgaRouter:
    """
    Frozen sentence embedder + a linear head whose weights come from NSGA-II.

    Same outer API as NeuralRouter, FineTunedRouter and GapRouter -- predict /
    route_batch / transformer / predict_proba -- so evaluation/evaluator.py
    composes it exactly like the others:

        router.transformer() >> (bm25.transformer(k) + biencoder.transformer(k))

    which is what makes the comparison between the routers a comparison of the
    `route` column and of nothing else.
    """

    def __init__(self, encoder="minilm", model_dir=None, batch_size=256,
                 n_components=16, select="ndcg"):
        self.encoder = encoder
        self.model_path, self.prefix, self.normalize = EMBEDDERS[encoder]
        self.batch_size = batch_size
        self.n_components = n_components
        self.select = select
        self.model_dir = str(model_dir or HEADS_DIR /
                             f"routing_head_{encoder}_nsga{self.variant_suffix()}.joblib")
        self._embedder = None
        self.head = None

    def variant_suffix(self):
        """The part of the artifact name that distinguishes trained variants,
        so a run with a different reduction or a different pick off the front
        cannot silently overwrite another."""
        pca = "_raw" if not self.n_components else f"_pca{self.n_components}"
        return pca + ("" if self.select == "ndcg" else f"_{self.select}")

    @property
    def embedder(self):
        if self._embedder is None:
            self._embedder = SentenceTransformer(self.model_path)
        return self._embedder

    def embed(self, queries, cache_path=None):
        """
        Encode the queries, reusing `cache_path` only if it provably holds
        THESE queries.

        The cache is keyed on the encoder and the parquet's file name, not on
        its contents, and the parquet gets regenerated in place (the epsilon
        filter on and off). A cache written for one version and read for the
        other returns embeddings of the wrong queries: with a different row
        count it crashes later with a length mismatch, with the same row count
        it misaligns every query with another one's embedding and says
        nothing. Both are checked here -- the row count always, the content
        through a fingerprint written next to the array -- and a stale cache is
        re-encoded and overwritten rather than trusted.
        """
        queries = [str(q) for q in queries]
        if cache_path and os.path.exists(cache_path):
            emb = np.load(cache_path)
            stale = _stale_cache_reason(emb, queries, cache_path)
            if stale is None:
                return emb
            print(f"cache degli embedding {cache_path} ignorata: {stale}; "
                  f"ricodifico e la sovrascrivo")
        texts = [self.prefix + q for q in queries]
        emb = self.embedder.encode(texts, batch_size=self.batch_size,
                                   normalize_embeddings=self.normalize,
                                   show_progress_bar=True)
        if cache_path:
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_path, emb)
            _fingerprint_path(cache_path).write_text(_fingerprint(queries),
                                                    encoding="utf-8")
        return emb

    # --- the pieces of a run ----------------------------------------------

    def prepare(self, df, cache_path=None):
        """(embeddings, encoded labels, (ndcg_bm25, ndcg_semantic))."""
        missing = {"ndcg_bm25", "ndcg_semantic"} - set(df.columns)
        if missing:
            raise SystemExit(
                f"this router optimises the nDCG directly and needs {sorted(missing)}; "
                "regenerate the parquet with data/label_generator.py")
        X = self.embed(df["query"], cache_path)
        y = encode_labels(df["label"]).to_numpy()
        return X, y, (df["ndcg_bm25"].to_numpy(), df["ndcg_semantic"].to_numpy())

    def fit_projection(self, X_train, seed=42):
        """PCA fitted on the TRAINING embeddings, whitened.

        Unsupervised, so it costs no statistical budget against the labels and
        leaks none of them -- it is a first layer whose weights are estimated
        in closed form. Whitened so every component leaves with unit variance
        and one search box fits all of them.

        A caveat that belongs in the write-up: PCA keeps the directions of
        maximum VARIANCE, which need not be the ones that separate bm25 from
        semantic. Compare the AUC of a full-dimension probe against the
        reduced one before trusting it.
        """
        if not self.n_components:
            return None
        pca = PCA(n_components=self.n_components, whiten=True, random_state=seed)
        pca.fit(np.asarray(X_train, dtype=np.float64))
        print(f"PCA {X_train.shape[1]} -> {self.n_components}, varianza spiegata "
              f"{pca.explained_variance_ratio_.sum():.1%}")
        return pca

    def seed_weights(self, Z_train, y_train):
        """The convex solution, to seed the initial population with.

        Seeding matters: starting the search from the solution the convex
        optimiser already found means the front can only improve on it, and
        any improvement is attributable to the search rather than to a lucky
        initialisation.
        """
        lr = LogisticRegression(max_iter=1000).fit(Z_train, y_train)
        return np.concatenate([lr.coef_.ravel(), lr.intercept_])

    def objectives(self, Z, y, ndcg):
        """
        (n_pop, n_var) -> (n_pop, 2), both MINIMISED, i.e. the negated
        metrics. `Z` is already projected.

        One matrix product gives every individual's score on every query; the
        per-individual loop that follows is only the two metric functions,
        which are imported so they are bit-for-bit the ones the evaluator
        reports.
        """
        bm25, sem = np.asarray(ndcg[0], float), np.asarray(ndcg[1], float)

        def evaluate(X):
            X = np.atleast_2d(X)
            S = X[:, :-1] @ Z.T + X[:, [-1]]        # (n_pop, n_query)
            pred = np.where(S >= 0, 1, 0)
            out = np.empty((len(X), 2))
            for i in range(len(X)):
                out[i, 0] = -macro_f1(pred[i], y)
                out[i, 1] = -router_ndcg(pred[i], bm25, sem)
            return out

        return evaluate

    def initial_population(self, x0, n_var, pop_size, bound, seed):
        """The seeded population handed to pymoo as `sampling`: the convex
        solution first, the rest uniform in the box."""
        rng = np.random.default_rng(seed)
        X = rng.uniform(-bound, bound, size=(pop_size, n_var))
        X[0] = np.clip(x0, -bound, bound)
        return X

    def pick(self, F):
        """Index of the front point that ships. F holds the NEGATED metrics."""
        if self.select == "f1":
            return int(F[:, 0].argmin())
        if self.select == "ndcg":
            return int(F[:, 1].argmin())
        # knee: furthest from the chord joining the two extremes, measured on
        # the front normalised to the unit square so the two objectives'
        # different ranges do not decide the answer.
        span = F.max(axis=0) - F.min(axis=0)
        N = (F - F.min(axis=0)) / np.where(span > 0, span, 1.0)
        a, b = N[0], N[-1]
        ab = b - a
        norm = float(np.linalg.norm(ab))
        if norm == 0:
            return 0
        d = np.abs(np.cross(np.broadcast_to(ab, N.shape), N - a)) / norm
        return int(d.argmax())

    def save(self):
        Path(self.model_dir).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.head, self.model_dir)
        print(f"head saved to {self.model_dir}")
        return self.model_dir

    # --- inference, identical in shape to the other routers ---------------

    def classifier(self):
        if self.head is None:
            self.head = joblib.load(self.model_dir)
        return self.head

    def decision_threshold(self):
        """0.5, and not a tuned parameter here: for a linear rule the
        intercept is the threshold, and the search set it."""
        return float(getattr(self.classifier(), "decision_threshold_", 0.5))

    def predict_proba(self, queries):
        return self.classifier().predict_proba(self.embed(queries))[:, 1]

    def route_batch(self, queries):
        p = self.classifier().predict_proba(self.embed(queries))[:, 1]
        return [ID2LABEL[int(v)] for v in (p >= self.decision_threshold())]

    def transformer(self):
        return pt.apply.generic(
            lambda df: df.assign(route=self.route_batch(df["query"].tolist()))
        )


def _fingerprint(queries):
    """SHA-1 of the query texts in order: changes if any query, or the order,
    does."""
    return hashlib.sha1("\n".join(queries).encode("utf-8")).hexdigest()


def _fingerprint_path(cache_path):
    return Path(str(cache_path) + ".sha1")


def _stale_cache_reason(emb, queries, cache_path):
    """
    Why a cached array does not belong to these queries, or None if it does.

    The row count is checked unconditionally. The fingerprint only when its
    sidecar exists: routing/neural_routing.py writes the same cache path
    without one, and a cache it produced for the right queries should still be
    reused rather than re-encoded on principle.
    """
    if len(emb) != len(queries):
        return f"{len(emb)} righe per {len(queries)} query"
    fp = _fingerprint_path(cache_path)
    if fp.exists() and fp.read_text(encoding="utf-8").strip() != _fingerprint(queries):
        return "stesso numero di righe ma query diverse"
    return None


def selection_bias(n_evals, sd=0.0034):
    """
    How far the best of `n_evals` noisy evaluations is expected to drift above
    the truth: sd * sqrt(2 ln n).

    sd defaults to the spread measured on this project between re-trainings of
    one configuration on dev. Printed next to the front because a Pareto front
    obtained by maximising a noisy quantity many times is optimistic by
    roughly this much, and a reader has no way to guess it.
    """
    return sd * math.sqrt(2.0 * math.log(max(n_evals, 2)))


def search(fn, n_var, bound, pop_size, n_gen, seed, sampling, verbose=True):
    """
    NSGA-II over [-bound, bound]^n_var, minimising `fn`.

    :param fn: (n_pop, n_var) -> (n_pop, 2), vectorised over the population.
    :param sampling: the initial population, seeded (see initial_population).
    :returns: (pymoo result, per-generation history rows)

    Everything pymoo lives in here, including the two subclasses it needs, so
    importing this module for inference never touches the optimiser.
    """
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback
    from pymoo.core.problem import Problem
    from pymoo.indicators.hv import HV
    from pymoo.operators.crossover.sbx import SBX
    from pymoo.operators.mutation.pm import PM
    from pymoo.optimize import minimize

    class RoutingProblem(Problem):
        """
        The two metrics as a pymoo problem, vectorised over the population
        (elementwise=False, pymoo's default) rather than one individual at a
        time: a fitness evaluation is a matrix product, so scoring the whole
        population at once turns a generation into a couple of BLAS calls plus
        the metric loop.
        """

        def __init__(self):
            super().__init__(n_var=n_var, n_obj=2,
                             xl=np.full(n_var, -bound), xu=np.full(n_var, bound))

        def _evaluate(self, X, out, *args, **kwargs):
            out["F"] = fn(X)

    class FrontHistory(Callback):
        """Per generation: hypervolume, front size, best of each objective --
        written next to the front so convergence can be read after the fact."""

        def __init__(self):
            super().__init__()
            self.rows = []
            self._hv = HV(ref_point=HV_REF)

        def notify(self, algorithm):
            F = algorithm.opt.get("F")
            self.rows.append({"gen": algorithm.n_gen,
                              "n_evals": algorithm.evaluator.n_eval,
                              "front_size": len(F),
                              "hypervolume": float(self._hv(F)),
                              "macro_f1": float(-F[:, 0].min()),
                              "ndcg": float(-F[:, 1].min())})

    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=sampling,
        crossover=SBX(prob=0.9, eta=15),
        mutation=PM(eta=20),
        eliminate_duplicates=True,
    )
    history = FrontHistory()
    res = minimize(RoutingProblem(), algorithm, ("n_gen", n_gen), seed=seed,
                   callback=history, verbose=verbose, save_history=False)
    return res, history.rows


def sorted_front(res):
    """(X, F) of the final non-dominated set, ordered along the first
    objective so the CSV reads from one end of the front to the other and the
    knee search sees the extremes at its two ends."""
    X, F = np.atleast_2d(res.X), np.atleast_2d(res.F)
    order = np.argsort(F[:, 0])
    return X[order], F[order]


def run(router, train_df, dev_df, args, cache_path=None):
    """The whole experiment: reduce, seed, search, pick, report, save."""
    X_train, y_train, ndcg_train = router.prepare(train_df, cache_path)
    X_dev, y_dev, ndcg_dev = router.prepare(dev_df)

    if args.shuffle_labels:
        # The control. Permuting the labels AND the two nDCG columns together
        # keeps every marginal intact -- same class balance, same gap profile
        # -- and destroys only the association between a query and its
        # outcome. Whatever front the search finds here is what it can find in
        # pure noise, and the real front has to be read against it.
        rng = np.random.default_rng(args.seed)
        perm = rng.permutation(len(y_dev))
        y_dev = y_dev[perm]
        ndcg_dev = (ndcg_dev[0][perm], ndcg_dev[1][perm])
        print("CONTROLLO: label e colonne nDCG del dev permutate insieme -- "
              "qualunque fronte esca da qui e' il fronte del rumore")

    pca = router.fit_projection(X_train, seed=args.seed)
    Z_train = X_train if pca is None else pca.transform(X_train)
    Z_dev = X_dev if pca is None else pca.transform(X_dev)

    n_var = Z_dev.shape[1] + 1
    if not router.n_components:
        print(f"ATTENZIONE: {n_var} variabili sulle dimensioni grezze. Una "
              f"popolazione di {args.pop} copre al massimo {args.pop - 1} "
              f"direzioni su {n_var} ({(args.pop - 1) / n_var:.1%}), e la "
              f"ricombinazione non esce da quel sottospazio. Trattalo come un "
              f"controllo, non come una configurazione")

    x0 = router.seed_weights(Z_train, y_train)
    print(f"popolazione inizializzata dalla soluzione convessa su {len(y_train)} "
          f"query di train ({n_var} variabili)")

    if args.fitness == "dev":
        fn = router.objectives(Z_dev, y_dev, ndcg_dev)
        print(f"fitness sulle {len(y_dev)} query di dev -- che diventano quindi "
              f"l'insieme di addestramento di questo router: il test resta "
              f"l'unico split pulito")
    else:
        folds = stratified_folds(y_train, args.folds, args.seed)
        parts = [router.objectives(Z_train[ev], y_train[ev],
                                   (ndcg_train[0][ev], ndcg_train[1][ev]))
                 for _, ev in folds]

        # The mean over folds of both objectives: same bias, sqrt(k) less
        # variance, and --dev never enters the search.
        def fn(X):
            return np.mean([p(X) for p in parts], axis=0)

        print(f"fitness mediata su {args.folds} fold del train "
              f"({len(y_train)} query); il dev non entra nella ricerca")

    res, history_rows = search(
        fn, n_var=n_var, bound=args.bound, pop_size=args.pop, n_gen=args.gen,
        seed=args.seed,
        sampling=router.initial_population(x0, n_var, args.pop, args.bound,
                                           args.seed),
        verbose=not args.quiet)

    X_front, F_front = sorted_front(res)
    # Read off the run when pymoo exposes it, derived otherwise: the exact
    # attribute has moved between pymoo versions and this number is only used
    # for the selection-bias line, which must not be what breaks a run.
    try:
        n_evals = int(res.algorithm.evaluator.n_eval)
    except AttributeError:
        n_evals = args.pop * (args.gen + 1)
    print(f"\nfronte finale: {len(F_front)} punti, {n_evals:,} valutazioni")
    print(f"bias di selezione atteso per questo budget: "
          f"{selection_bias(n_evals):.4f} "
          f"(il massimo di {n_evals:,} stime rumorose deriva di tanto)")

    # --- report ------------------------------------------------------------
    front = pd.DataFrame({"macro_f1": -F_front[:, 0], "ndcg": -F_front[:, 1]})
    for j in range(n_var):
        front[f"w{j}" if j < n_var - 1 else "b"] = X_front[:, j]
    FRONTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(router.model_dir).stem + ("_shuffled" if args.shuffle_labels else "")
    front_path = FRONTS_DIR / f"{stem}_front.csv"
    front.to_csv(front_path, index=False)
    pd.DataFrame(history_rows).to_csv(FRONTS_DIR / f"{stem}_history.csv", index=False)
    print(f"fronte scritto in {front_path}")

    sem_only = float(np.mean(ndcg_dev[1]))
    bm25_only = float(np.mean(ndcg_dev[0]))
    oracle = float(np.maximum(ndcg_dev[0], ndcg_dev[1]).mean())
    print(f"\nriferimenti sul dev: solo denso {sem_only:.4f}   "
          f"solo bm25 {bm25_only:.4f}   oracolo {oracle:.4f}")
    cols = ["macro_f1", "ndcg"]
    print(front[cols].head(3).to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    if len(front) > 6:
        print("  ...")
    print(front[cols].tail(3).to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    i = router.pick(F_front)
    w, b = X_front[i, :-1], X_front[i, -1]
    router.head = LogisticRoutingHead(w, b, pca)
    pred = router.head.predict(X_dev)
    n_bm25 = int((pred == 0).sum())
    print(f"\npunto scelto (--select {router.select}): "
          f"macro F1 {front.macro_f1[i]:.4f}   nDCG {front.ndcg[i]:.4f}   "
          f"({n_bm25}/{len(pred)} query di dev a bm25)")
    if n_bm25 in (0, len(pred)):
        print("  ATTENZIONE: regola degenere -- ogni query di dev va a un solo "
              "sistema, quindi il router non sta instradando")
    if args.shuffle_labels:
        print("  (run di controllo: NON salvo l'artifact)")
        return
    router.save()


def main():
    parser = argparse.ArgumentParser(
        description="Router lineare su MiniLM congelato, pesi cercati da NSGA-II "
                    "direttamente su macro F1 e nDCG@10")
    parser.add_argument("--dev", required=True,
                        help="parquet su cui si misura la fitness (--fitness dev) "
                             "e comunque si riportano i riferimenti; servono le "
                             "colonne ndcg_bm25 e ndcg_semantic")
    parser.add_argument("--train", default="./labeled_queries.parquet",
                        help="parquet usato per la PCA e per la soluzione convessa "
                             "che semina la popolazione")
    parser.add_argument("--encoder", default="minilm", choices=list(EMBEDDERS))
    parser.add_argument("--pca", type=int, default=16,
                        help="componenti principali cui ridurre gli embedding prima "
                             "della testa; 0 tiene le 384 dimensioni grezze, che "
                             "porta lo spazio di ricerca a 385 variabili -- vedi "
                             "l'avvertenza nel docstring")
    parser.add_argument("--fitness", default="dev", choices=FITNESS_SETS,
                        help="'dev' misura le due metriche sulle query di dev, che "
                             "diventano l'insieme di addestramento di questo router; "
                             "'train-cv' le media su --folds fold stratificati del "
                             "train, il che riduce il rumore di sqrt(k) e lascia il "
                             "dev libero")
    parser.add_argument("--folds", type=int, default=5,
                        help="fold per --fitness train-cv")
    parser.add_argument("--pop", type=int, default=100,
                        help="dimensione della popolazione")
    parser.add_argument("--gen", type=int, default=200,
                        help="generazioni")
    parser.add_argument("--bound", type=float, default=3.0,
                        help="ogni peso e' cercato in [-bound, bound]; con la PCA "
                             "whitened le componenti hanno varianza 1, quindi il "
                             "limite significa la stessa cosa per tutte")
    parser.add_argument("--select", default="ndcg", choices=SELECT,
                        help="quale punto del fronte finisce nell'artifact; il "
                             "fronte intero va comunque su CSV")
    parser.add_argument("--shuffle-labels", action="store_true",
                        help="CONTROLLO: permuta label e colonne nDCG del dev "
                             "insieme e rilancia la stessa ricerca. Il fronte che "
                             "ne esce e' quello ottenibile dal puro rumore, ed e' "
                             "il metro con cui leggere quello vero. Non salva "
                             "nessun artifact")
    parser.add_argument("--no-cache", action="store_true",
                        help="ricodifica le query invece di riusare gli embedding "
                             "in cache")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    if args.pop < 4:
        parser.error("--pop deve essere almeno 4")
    if args.pca < 0:
        parser.error("--pca deve essere >= 0")

    train_df = pd.read_parquet(args.train)
    dev_df = pd.read_parquet(args.dev)
    print(f"train {len(train_df)} query (PCA + semina), dev {len(dev_df)} query")

    router = NsgaRouter(encoder=args.encoder, model_dir=args.out,
                        n_components=args.pca, select=args.select)
    cache = None if args.no_cache else str(
        EMBEDDINGS_DIR / f"query_emb_{args.encoder}_{Path(args.train).stem}.npy")
    run(router, train_df, dev_df, args, cache_path=cache)


if __name__ == "__main__":
    main()
