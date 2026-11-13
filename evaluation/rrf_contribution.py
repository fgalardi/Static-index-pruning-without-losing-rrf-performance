"""Da dove vengono le differenze fra RRF (alpha = 0.5, k = 60) e TAS-B, sistemi completi.
Analisi 1 (Recall@1000, rel >= 2): rilevanti nei primi 1000 della RRF, divisi per provenienza
           (solo BM25 / solo TAS-B / entrambe), rilevanti guadagnati e persi rispetto a TAS-B.
Analisi 2 (nDCG@10): documenti entrati nei primi 10 della RRF rispetto ai primi 10 di TAS-B,
           e documenti usciti; rilevanza media, quote rel>=2 / rel>=1 / non giudicati.
Dataset: TREC DL19, DL20, DL-Hard. Usa le run gia' esistenti.
Salva: results/rrf_contribution/rrf_contribution.csv (una riga per dataset)
       results/rrf_contribution/top10_docs.csv   (un documento entrato/uscito per riga, con le
                                                  posizioni in TAS-B, BM25 e RRF, da 1; vuota = assente)."""
import sys
from pathlib import Path
import pandas as pd
import pyterrier as pt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from grid_evaluation_tost import fuse, RUNS, TEST_DS

DEPTH, TOP = 1000, 10
REL = 2                                             # soglia di rilevanza (TREC DL)
OUT = Path("results/rrf_contribution")


def ranked(run, depth):
    """{qid: [docno in ordine di punteggio]} troncato a depth."""
    run = run.sort_values(["qid", "score"], ascending=[True, False], kind="stable")
    return {q: g["docno"].head(depth).tolist() for q, g in run.groupby("qid")}


def analyse(ds, qrels):
    bm25 = pd.read_pickle(RUNS / f"{ds}__bm25_full.pkl")[["qid", "docno", "score"]]
    tasb = pd.read_pickle(RUNS / f"{ds}__dense_full.pkl")[["qid", "docno", "score"]]
    rrf = fuse(bm25, tasb, 0.5)[["qid", "docno", "score"]]
    B, T, F = ranked(bm25, DEPTH), ranked(tasb, DEPTH), ranked(rrf, DEPTH)

    labels = {q: dict(zip(g["docno"], g["label"])) for q, g in qrels.groupby("qid")}
    a1 = dict(n_rel=0, rel_tasb=0, rel_rrf=0, rel_rrf_both=0, rel_rrf_only_bm25=0,
              rel_rrf_only_tasb=0, gained=0, lost=0, queries_gain=0, queries_loss=0)
    entered, exited = [], []                         # (docno, label o None, provenienza)
    docs = []                                        # righe di top10_docs.csv
    for q, lab in labels.items():
        b, t, f = set(B.get(q, [])), set(T.get(q, [])), set(F.get(q, []))
        rel = {d for d, l in lab.items() if l >= REL}
        if rel:
            gained, lost = (rel & f) - t, (rel & t) - f
            a1["n_rel"] += len(rel)
            a1["rel_tasb"] += len(rel & t)
            a1["rel_rrf"] += len(rel & f)
            a1["rel_rrf_both"] += len(rel & f & b & t)
            a1["rel_rrf_only_bm25"] += len((rel & f & b) - t)
            a1["rel_rrf_only_tasb"] += len((rel & f & t) - b)
            a1["gained"] += len(gained)
            a1["lost"] += len(lost)
            a1["queries_gain"] += len(gained) > len(lost)
            a1["queries_loss"] += len(gained) < len(lost)
        t10, f10, b10 = T.get(q, [])[:TOP], F.get(q, [])[:TOP], set(B.get(q, [])[:TOP])
        for d in set(f10) - set(t10):
            origin = "bm25_only" if d not in t else "both"   # assente dai 1000 di TAS-B o risalito
            entered.append((lab.get(d), d in b10, origin))
        for d in set(t10) - set(f10):
            exited.append((lab.get(d), None, None))
        pos = {name: {d: i + 1 for i, d in enumerate(lst.get(q, []))}
               for name, lst in (("tasb", T), ("bm25", B), ("rrf", F))}
        for group, ds_ in (("entered", set(f10) - set(t10)), ("exited", set(t10) - set(f10))):
            for d in ds_:
                docs.append({"dataset": ds, "qid": q, "docno": d, "group": group,
                             "rank_tasb": pos["tasb"].get(d), "rank_bm25": pos["bm25"].get(d),
                             "rank_rrf": pos["rrf"].get(d), "label": lab.get(d)})

    def stats(rows, prefix):
        s = pd.DataFrame(rows, columns=["label", "in_bm25_top10", "origin"])
        judged = s["label"].notna()
        lab = s["label"].fillna(0)
        out = {f"{prefix}_n": len(s),
               f"{prefix}_mean_label": lab.mean(),
               f"{prefix}_frac_rel2": (lab >= 2).mean(),
               f"{prefix}_frac_rel1": (lab >= 1).mean(),
               f"{prefix}_frac_unjudged": (~judged).mean()}
        if prefix == "entered":
            out["entered_frac_in_bm25_top10"] = s["in_bm25_top10"].mean()
            out["entered_frac_bm25_only"] = (s["origin"] == "bm25_only").mean()
        return out

    nq = len(labels)
    row = {"dataset": ds, "queries": nq, **a1,
           "recall_tasb": a1["rel_tasb"] / a1["n_rel"], "recall_rrf": a1["rel_rrf"] / a1["n_rel"],
           "net_gain": a1["gained"] - a1["lost"],
           **stats(entered, "entered"), **stats(exited, "exited")}
    return row, docs


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, docs = [], []
    for ds, irds in TEST_DS.items():
        qrels = pt.get_dataset(irds).get_qrels()
        row, d = analyse(ds, qrels)
        rows.append(row)
        docs += d
        print(f"{ds}: fatto")
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rrf_contribution.csv", index=False)
    pd.DataFrame(docs).to_csv(OUT / "top10_docs.csv", index=False)
    pd.set_option("display.width", 200)
    print("\n" + df.set_index("dataset").T.round(4).to_string())
    print(f"\nSalvati {OUT / 'rrf_contribution.csv'} e {OUT / 'top10_docs.csv'}")


if __name__ == "__main__":
    main()