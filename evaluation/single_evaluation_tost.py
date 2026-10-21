import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt
import ir_measures
from pyterrier.measures import nDCG, R, RR
from scipy import stats

LEVELS = (10, 20, 30, 40, 50, 60, 70)                  # quota TOLTA, in %
METRICS = [nDCG@10, R(rel=2)@1000, RR(rel=2)@10]
MARGIN = 0.05                                          # TOST di Chang: -5% della media del completo
TEST_DS = {"dl19": "irds:msmarco-passage/trec-dl-2019/judged",
           "dl20": "irds:msmarco-passage/trec-dl-2020/judged",
           "dlhard": "irds:msmarco-passage/trec-dl-hard"}
# tabella -> (run del completo, prefisso delle run potate)
SYSTEMS = {"bm25_qt5":  ("bm25_full",  "bm25_qt5"),
           "dense_qt5": ("dense_full", "dense_qt5"),
           "dense_qds": ("dense_full", "dense_qds")}

RUNS = Path("results/grid/runs")                        # run gia' calcolate da grid_eval.py
OUT = Path("results/single_tost")


def load_run(ds, name):
    path = RUNS / f"{ds}__{name}.pkl"
    if not path.exists():
        sys.exit(f"Run mancante: {path}. Lancia prima grid_eval.py.")
    return pd.read_pickle(path)


def perquery(run, qrels):
    r = run.rename(columns={"qid": "query_id", "docno": "doc_id"})[["query_id", "doc_id", "score"]]
    q = qrels.rename(columns={"qid": "query_id", "docno": "doc_id", "label": "relevance"})
    rows = [(x.query_id, str(x.measure), x.value) for x in ir_measures.iter_calc(METRICS, q, r)]
    df = pd.DataFrame(rows, columns=["qid", "measure", "value"])
    df = df.pivot(index="qid", columns="measure", values="value")
    return df.reindex(sorted(qrels["qid"].unique())).fillna(0.0)


def p_equiv(full, pruned):
    """TOST come in Chang et al.: limite inferiore -5% della media del completo,
    limite superiore illimitato -> t-test appaiato a una coda (non inferiorita')."""
    diff = pruned - full
    if (diff == 0).all():
        return 0.0
    return stats.ttest_1samp(diff, -MARGIN * full.mean(), alternative="greater").pvalue


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    long_rows = []
    for ds, irds in TEST_DS.items():
        qrels = pt.get_dataset(irds).get_qrels()
        for table_name, (full_name, prefix) in SYSTEMS.items():
            ref = perquery(load_run(ds, full_name), qrels)
            table = {"full": {m: f"{ref[m].mean():.4f}" for m in ref.columns}}
            for p in LEVELS:
                pq = perquery(load_run(ds, f"{prefix}_{p}"), qrels)
                row = {}
                for m in ref.columns:
                    pe = p_equiv(ref[m], pq[m])
                    row[m] = f"{pq[m].mean():.4f}" + ("≈" if pe < 0.05 else "")
                    long_rows.append({"dataset": ds, "system": table_name, "pruned": p, "measure": m,
                                      "mean": pq[m].mean(), "mean_full": ref[m].mean(),
                                      "retention": pq[m].mean() / ref[m].mean() * 100,
                                      "p_equiv": pe})
                table[str(p)] = row
            df = pd.DataFrame.from_dict(table, orient="index")
            df.to_csv(OUT / f"{ds}_{table_name}.csv")
            print(f"\n=== {ds} | {table_name} ===  (≈: equivalente al completo, TOST -5%)")
            print(df.to_string())
    pd.DataFrame(long_rows).to_csv(OUT / "all_tests.csv", index=False)


if __name__ == "__main__":
    main()