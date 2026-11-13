"""Crea le run di TAS-B potato con QDS su MS MARCO Dev small (tutte le 6980 query),
profondita' 1000: results/grid/runs/devsmall__dense_qds_{p}.pkl, p = 10..70.
Usa build() di grid_evaluation_tost.py (indice completo + maschera QDS), quindi le run sono
costruite esattamente come quelle di DL19/DL20. Le run gia' presenti non vengono ricalcolate."""
import sys, gc, time
from pathlib import Path
import pyterrier as pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import build, LEVELS, RUNS, DEPTH


def main():
    RUNS.mkdir(parents=True, exist_ok=True)
    topics = pt.get_dataset("irds:msmarco-passage/dev/small").get_topics()
    print(f"Dev small: {len(topics)} query, profondita' {DEPTH}")
    for p in LEVELS:
        name = f"dense_qds_{p}"
        path = RUNS / f"devsmall__{name}.pkl"
        if path.exists():
            print(f"{name}: gia' presente, salto")
            continue
        t0 = time.time()
        retr = build(name)
        run = retr(topics)[["qid", "docno", "score"]]
        n = run.groupby("qid").size()
        tmp = path.with_suffix(".tmp")
        run.to_pickle(tmp)
        tmp.rename(path)                      # scrittura atomica: niente file a meta' se si interrompe
        print(f"{name}: {len(n)} query, documenti per query min {n.min()} / max {n.max()}, "
              f"{(time.time() - t0) / 60:.1f} min")
        del retr, run
        gc.collect()


if __name__ == "__main__":
    main()