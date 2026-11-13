"""Figure finali con la WRRF: come final_pruning.py, ma la fusione ha un alpha tarato per ogni
configurazione (alpha pesa BM25; griglia 0.1..0.9; a parita' di valore si sceglie l'alpha piu'
vicino a 0.5), sulla stessa metrica della figura.
  nDCG@10 e Recall@1000 (rel >= 2), TREC DL19+DL20: validazione incrociata a 2 parti
      (alpha tarato su DL19 -> valuta DL20, alpha tarato su DL20 -> valuta DL19; 97 query).
  MRR@10 (media di RR@10), MS MARCO Dev small: alpha tarato sulle 2000 query di tuning
      (sample(2000, random_state=42)), valutazione sulle altre 4980.
Ogni figura: 7 grafici WRRF (BM25 fisso al L%, asse x = TAS-B potato con QualT5 o QDS),
BM25 da solo, TAS-B da solo; TOST (-5%) di ogni configurazione contro il proprio completo,
query per query (la WRRF completa e' tarata con lo stesso procedimento). Sotto: tabelle degli alpha.
Fase 1 (lenta, nohup python -u): salva results/final_pruning_wrrf/all_tests.csv e alphas.csv.
Fase 2: figure da quei CSV (se esistono la fase 1 e' saltata; --recompute per rifarla)."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, R, RR
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import fuse, p_equiv, LEVELS, RUNS

OUT = Path("results/final_pruning_wrrf")
CSV, ALPHA_CSV = OUT / "all_tests.csv", OUT / "alphas.csv"
ALPHAS = [round(a, 1) for a in np.arange(0.1, 0.91, 0.1)]
DL = {"dl19": "irds:msmarco-passage/trec-dl-2019/judged", "dl20": "irds:msmarco-passage/trec-dl-2020/judged"}
DL_MEASURES = [nDCG@10, R(rel=2)@1000]
DEV_MEASURES = [RR@10]
FIGURES = [("dl", "nDCG@10", "nDCG@10", "dl1920_ndcg10", "TREC DL19+DL20 (97 query, α in validazione incrociata)"),
           ("dl", "R(rel=2)@1000", "Recall@1000 (rel ≥ 2)", "dl1920_recall1000",
            "TREC DL19+DL20 (97 query, α in validazione incrociata)"),
           ("dev", "RR@10", "MRR@10", "devsmall_mrr10", "MS MARCO Dev small (4980 query, α tarato su altre 2000)")]
METHODS = {"qt5": ("QualT5", "#2a78d6"), "qds": ("QDS", "#eb6834")}
FULL_COLOR = "#8a8a8a"


def configs():
    """(nome, metodo, L, D, run BM25, run TAS-B); il completo ha metodo/L/D = None"""
    out = [("full", None, None, None, "bm25_full", "dense_full")]
    for meth in METHODS:
        for l in LEVELS:
            for d in LEVELS:
                out.append((f"{meth}_L{l}_D{d}", meth, l, d, f"bm25_qt5_{l}", f"dense_{meth}_{d}"))
    return out


def best_alpha(scores):
    """alpha con valore massimo; a parita', il piu' vicino a 0.5 (poi il piu' piccolo)"""
    top = max(scores.values())
    tied = [a for a, s in scores.items() if np.isclose(s, top)]
    return min(tied, key=lambda a: (abs(a - 0.5), a))


def perquery(run, qrels, measures, qids):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(measures, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"]).pivot(index="qid", columns="measure", values="value")
    return df.reindex(qids, columns=[str(m) for m in measures]).fillna(0.0)


class Runs:
    def __init__(self, ds, qids=None):
        self.ds, self.qids, self.cache = ds, qids, {}

    def __call__(self, name):
        if name not in self.cache:
            path = RUNS / f"{self.ds}__{name}.pkl"
            if not path.exists():
                sys.exit(f"Run mancante: {path}")
            run = pd.read_pickle(path)[["qid", "docno", "score"]]
            self.cache[name] = run if self.qids is None else run[run["qid"].isin(self.qids)]
        return self.cache[name]


# ---------------------------------------------------------------- fase 1: DL19+DL20, incrociata
def compute_dl(rows, alpha_rows):
    qrels = {ds: pt.get_dataset(irds).get_qrels() for ds, irds in DL.items()}
    qids = {ds: sorted(qrels[ds]["qid"].unique()) for ds in DL}
    runs = {ds: Runs(ds) for ds in DL}
    measures = [str(m) for m in DL_MEASURES]
    other = {"dl19": "dl20", "dl20": "dl19"}

    def pooled(by_ds):                                    # {ds: DataFrame per query} -> 97 righe
        return pd.concat([by_ds[ds].rename(index=lambda q, ds=ds: f"{ds}_{q}") for ds in DL])

    # sistemi singoli (nessun alpha)
    def single(name):
        return pooled({ds: perquery(runs[ds](name), qrels[ds], DL_MEASURES, qids[ds]) for ds in DL})
    ref_b, ref_t = single("bm25_full"), single("dense_full")
    for p in LEVELS:
        pb = single(f"bm25_qt5_{p}")
        for m in measures:
            rows.append(dict(eval="dl", measure=m, panel="bm25", method="qt5", x=p, mean=pb[m].mean(),
                             mean_full=ref_b[m].mean(), p_equiv=p_equiv(ref_b[m], pb[m])))
        for meth in METHODS:
            pd_ = single(f"dense_{meth}_{p}")
            for m in measures:
                rows.append(dict(eval="dl", measure=m, panel="tasb", method=meth, x=p, mean=pd_[m].mean(),
                                 mean_full=ref_t[m].mean(), p_equiv=p_equiv(ref_t[m], pd_[m])))
    print("dl: sistemi singoli fatti", flush=True)

    # WRRF: per ogni configurazione, metriche per query per ogni alpha e dataset
    cv = {}                                               # nome config -> {misura: serie 97 query}
    for i, (name, meth, l, d, bm, de) in enumerate(configs()):
        pq = {(ds, a): perquery(fuse(runs[ds](bm), runs[ds](de), a), qrels[ds], DL_MEASURES, qids[ds])
              for ds in DL for a in ALPHAS}
        cv[name] = {}
        for m in measures:
            chosen = {ds: best_alpha({a: pq[(ds, a)][m].mean() for a in ALPHAS}) for ds in DL}
            # ogni dataset valutato con l'alpha tarato sull'altro
            cv[name][m] = pooled({ds: pq[(ds, chosen[other[ds]])][[m]] for ds in DL})[m]
            alpha_rows.append(dict(eval="dl", measure=m, config=name, method=meth, L=l, D=d,
                                   alpha_tuned_on_dl19=chosen["dl19"], alpha_tuned_on_dl20=chosen["dl20"]))
        if i % 7 == 0:
            print(f"dl: WRRF {i + 1}/{len(configs())} configurazioni", flush=True)
    for name, meth, l, d, _, _ in configs()[1:]:
        for m in measures:
            ref, s = cv["full"][m], cv[name][m]
            rows.append(dict(eval="dl", measure=m, panel=f"wrrf_L{l}", method=meth, x=d, mean=s.mean(),
                             mean_full=ref.mean(), p_equiv=p_equiv(ref, s)))


# ---------------------------------------------------------------- fase 1: Dev small
def compute_dev(rows, alpha_rows):
    dev = pt.get_dataset("irds:msmarco-passage/dev/small")
    topics, qrels = dev.get_topics(), dev.get_qrels()
    tune = sorted(topics.sample(2000, random_state=42)["qid"])
    evalq = sorted(set(topics["qid"]) - set(tune))
    print(f"dev: {len(tune)} query di tuning, {len(evalq)} valutate", flush=True)
    rt, re_ = Runs("devsmall", set(tune)), Runs("devsmall", set(evalq))
    q_t, q_e = qrels[qrels["qid"].isin(tune)], qrels[qrels["qid"].isin(evalq)]
    m = str(DEV_MEASURES[0])

    ref_b = perquery(re_("bm25_full"), q_e, DEV_MEASURES, evalq)[m]
    ref_t = perquery(re_("dense_full"), q_e, DEV_MEASURES, evalq)[m]
    for p in LEVELS:
        s = perquery(re_(f"bm25_qt5_{p}"), q_e, DEV_MEASURES, evalq)[m]
        rows.append(dict(eval="dev", measure=m, panel="bm25", method="qt5", x=p, mean=s.mean(),
                         mean_full=ref_b.mean(), p_equiv=p_equiv(ref_b, s)))
        for meth in METHODS:
            s = perquery(re_(f"dense_{meth}_{p}"), q_e, DEV_MEASURES, evalq)[m]
            rows.append(dict(eval="dev", measure=m, panel="tasb", method=meth, x=p, mean=s.mean(),
                             mean_full=ref_t.mean(), p_equiv=p_equiv(ref_t, s)))
    print("dev: sistemi singoli fatti", flush=True)

    ev = {}
    for i, (name, meth, l, d, bm, de) in enumerate(configs()):
        scores = {a: perquery(fuse(rt(bm), rt(de), a), q_t, DEV_MEASURES, tune)[m].mean() for a in ALPHAS}
        a = best_alpha(scores)
        ev[name] = perquery(fuse(re_(bm), re_(de), a), q_e, DEV_MEASURES, evalq)[m]
        alpha_rows.append(dict(eval="dev", measure=m, config=name, method=meth, L=l, D=d, alpha_dev=a))
        if i % 7 == 0:
            print(f"dev: WRRF {i + 1}/{len(configs())} configurazioni", flush=True)
    for name, meth, l, d, _, _ in configs()[1:]:
        ref, s = ev["full"], ev[name]
        rows.append(dict(eval="dev", measure=m, panel=f"wrrf_L{l}", method=meth, x=d, mean=s.mean(),
                         mean_full=ref.mean(), p_equiv=p_equiv(ref, s)))


def compute():
    rows, alpha_rows = [], []
    compute_dl(rows, alpha_rows)
    compute_dev(rows, alpha_rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df, al = pd.DataFrame(rows), pd.DataFrame(alpha_rows)
    df.to_csv(CSV, index=False)
    al.to_csv(ALPHA_CSV, index=False)
    print(f"Salvati {CSV} e {ALPHA_CSV}", flush=True)
    return df, al


# ---------------------------------------------------------------- fase 2: figure
def draw(ax, sub, methods):
    ax.axhline(sub["mean_full"].iloc[0], color=FULL_COLOR, ls="--", lw=1, zorder=1)
    for meth in methods:
        g = sub[sub["method"] == meth].sort_values("x")
        color = METHODS[meth][1]
        ax.plot(g["x"], g["mean"], color=color, lw=1.8, zorder=2)
        eq = g["p_equiv"] < 0.05
        ax.scatter(g["x"][~eq], g["mean"][~eq], s=26, facecolor="white", edgecolor=color, lw=1.4, zorder=3)
        ax.scatter(g["x"][eq], g["mean"][eq], s=26, color=color, zorder=4)
    ax.set_xticks(LEVELS)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)


def alpha_text(row, ev):
    if ev == "dl":
        return f"{row['alpha_tuned_on_dl19']:.1f}/{row['alpha_tuned_on_dl20']:.1f}"
    return f"{row['alpha_dev']:.1f}"


def alpha_table(ax, al, meth, ev):
    ax.axis("off")
    a = al[al["method"] == meth]
    cells = [[alpha_text(a[(a["L"] == l) & (a["D"] == d)].iloc[0], ev) for d in LEVELS] for l in LEVELS]
    t = ax.table(cellText=cells, rowLabels=[f"L{l}" for l in LEVELS], colLabels=[f"D{d}" for d in LEVELS],
                 loc="center", cellLoc="center")
    t.auto_set_font_size(False)
    t.set_fontsize(8)
    t.scale(1, 1.25)
    ax.set_title(f"α per configurazione — TAS-B potato con {METHODS[meth][0]}", fontsize=10,
                 color=METHODS[meth][1])


def figure(df, al, ev, measure, ylabel, slug, title):
    sub = df[(df["eval"] == ev) & (df["measure"] == measure)]
    a_sub = al[(al["eval"] == ev) & (al["measure"] == measure)]
    full_a = alpha_text(a_sub[a_sub["config"] == "full"].iloc[0], ev)
    fig = plt.figure(figsize=(16.5, 11.5))
    gs = fig.add_gridspec(3, 10, height_ratios=[1, 1, 0.95], hspace=0.55, wspace=1.2)
    axes = [fig.add_subplot(gs[r, 2 * c:2 * c + 2]) for r in range(2) for c in range(5)]
    wrrf_axes = axes[:7]
    for ax, l in zip(wrrf_axes, LEVELS):
        draw(ax, sub[sub["panel"] == f"wrrf_L{l}"], METHODS)
        ax.set_title(f"WRRF, BM25 potato al {l}%", fontsize=10)
        ax.set_xlabel("TAS-B potato (%)")
    lo, hi = min(a.get_ylim()[0] for a in wrrf_axes), max(a.get_ylim()[1] for a in wrrf_axes)
    for ax in wrrf_axes:
        ax.set_ylim(lo, hi)
    draw(axes[7], sub[sub["panel"] == "bm25"], ["qt5"])
    axes[7].set_title("BM25 da solo", fontsize=10)
    axes[7].set_xlabel("BM25 potato (%)")
    draw(axes[8], sub[sub["panel"] == "tasb"], METHODS)
    axes[8].set_title("TAS-B da solo", fontsize=10)
    axes[8].set_xlabel("TAS-B potato (%)")
    for i in (0, 5):
        axes[i].set_ylabel(ylabel)
    axes[9].axis("off")
    handles = [Line2D([], [], color=c, lw=1.8, label=f"pruning con {n}") for n, c in METHODS.values()]
    handles += [Line2D([], [], color=FULL_COLOR, ls="--", lw=1, label=f"indice completo (WRRF: α = {full_a})"),
                Line2D([], [], ls="", marker="o", color="#555555", label="equivalente al completo (TOST, −5%)"),
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor="#555555",
                       label="non equivalente")]
    axes[9].legend(handles=handles, loc="center", frameon=False, fontsize=9,
                   title="BM25 sempre potato con QualT5;\nTAS-B potato con:", title_fontsize=9)
    for k, meth in enumerate(METHODS):
        alpha_table(fig.add_subplot(gs[2, 5 * k:5 * k + 5]), a_sub, meth, ev)
    note = ("celle: α tarato su DL19 / α tarato su DL20 (ogni dataset valutato con l'α dell'altro)"
            if ev == "dl" else "celle: α tarato sulle 2000 query di tuning di Dev small")
    fig.text(0.5, 0.025, note + "; α = peso di BM25", ha="center", fontsize=9, color="#555555")
    fig.suptitle(f"{title} — {ylabel} — WRRF e sistemi singoli", fontsize=12, y=0.995)
    (OUT / "plots").mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / "plots" / f"{slug}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("salvato:", OUT / "plots" / f"{slug}.png", flush=True)


def main():
    if CSV.exists() and ALPHA_CSV.exists() and "--recompute" not in sys.argv:
        print(f"Uso i risultati gia' calcolati in {OUT}")
        df, al = pd.read_csv(CSV), pd.read_csv(ALPHA_CSV)
    else:
        df, al = compute()
    for ev, measure, ylabel, slug, title in FIGURES:
        figure(df, al, ev, measure, ylabel, slug, title)


if __name__ == "__main__":
    main()