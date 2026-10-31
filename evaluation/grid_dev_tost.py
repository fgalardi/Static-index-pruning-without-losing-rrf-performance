"""RRF/WRRF (famiglia qt5qt5) e sistemi singoli su MS MARCO Dev small, RR@10 (rel >= 1),
valutati sulle 4980 query NON usate per tarare alpha (dev small meno le 2000 di tuning).
Usa solo run gia' esistenti (devsmall__*.pkl) e gli alpha di alphas.json: nessun retrieval.
Salva:  results/grid_tost_dev/fusion_tests.csv  (stesse colonne di grid_tost/all_tests.csv)
        results/grid_tost_dev/single_tests.csv  (stesse colonne di single_tost/all_tests.csv)"""
import sys, json
from pathlib import Path
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import RR

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import fuse, p_equiv, LEVELS, RUNS, ALPHA_FILE

DS = "devsmall"
MEASURE = RR@10                                   # qrels di dev binari: rilevanza >= 1
FAMILY = "qt5qt5"
OUT = Path("results/grid_tost_dev")


def load_run(name, qids):
    path = RUNS / f"{DS}__{name}.pkl"
    if not path.exists():
        sys.exit(f"Run mancante: {path}")
    run = pd.read_pickle(path)[["qid", "docno", "score"]]
    return run[run["qid"].isin(qids)]


def perquery(run, qrels, qids):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    s = pd.Series({x.query_id: x.value for x in ir_measures.iter_calc([MEASURE], q, r)})
    return s.reindex(qids).fillna(0.0)


def row(ref, pq, **keys):
    return {**keys, "measure": str(MEASURE), "mean": pq.mean(), "mean_full": ref.mean(),
            "retention": pq.mean() / ref.mean() * 100, "p_equiv": p_equiv(ref, pq)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    dev = pt.get_dataset("irds:msmarco-passage/dev/small")
    topics = dev.get_topics()
    tuning = set(topics.sample(2000, random_state=42)["qid"])     # stesso campione del tuning di alpha
    qids = sorted(set(topics["qid"]) - tuning)
    qrels = dev.get_qrels()
    qrels = qrels[qrels["qid"].isin(qids)]
    print(f"dev small: {len(topics)} query, {len(tuning)} di tuning escluse, {len(qids)} valutate")

    runs = {n: load_run(n, qids) for n in
            ["bm25_full", "dense_full"] + [f"bm25_qt5_{p}" for p in LEVELS] + [f"dense_qt5_{p}" for p in LEVELS]}
    alphas = json.loads(ALPHA_FILE.read_text())

    # --- sistemi singoli (baseline)
    single = []
    for system, full_name, prefix in (("bm25_qt5", "bm25_full", "bm25_qt5"),
                                      ("dense_qt5", "dense_full", "dense_qt5")):
        ref = perquery(runs[full_name], qrels, qids)
        for p in LEVELS:
            single.append(row(ref, perquery(runs[f"{prefix}_{p}"], qrels, qids),
                              dataset=DS, system=system, pruned=p))
        print(f"singolo {system}: fatto")
    pd.DataFrame(single).to_csv(OUT / "single_tests.csv", index=False)

    # --- fusioni
    fusion = []
    for fu in ("rrf", "wrrf"):
        a_full = 0.5 if fu == "rrf" else alphas["full"]
        ref = perquery(fuse(runs["bm25_full"], runs["dense_full"], a_full), qrels, qids)
        for l in LEVELS:
            for d in LEVELS:
                label = f"L{l}_D{d}"
                a = 0.5 if fu == "rrf" else alphas[f"{FAMILY}|{label}"]
                pq = perquery(fuse(runs[f"bm25_qt5_{l}"], runs[f"dense_qt5_{d}"], a), qrels, qids)
                fusion.append(row(ref, pq, dataset=DS, fusion=fu, family=FAMILY, config=label) | {"alpha": a})
            print(f"{fu} L{l}: fatto")
    pd.DataFrame(fusion).to_csv(OUT / "fusion_tests.csv", index=False)
    print(f"\nSalvati {OUT / 'single_tests.csv'} e {OUT / 'fusion_tests.csv'}")


if __name__ == "__main__":
    main()