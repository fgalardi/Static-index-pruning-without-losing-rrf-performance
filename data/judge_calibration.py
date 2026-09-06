"""
Calibrazione delle soglie score -> grado del giudice, su TREC DL 2021/2022.

Il problema che questo file risolve
-----------------------------------
mode="graded" in silver_qrels.py ha bisogno di mappare i punteggi continui
del cross-encoder su gradi 0..3. Quelle soglie vanno stimate da giudizi
umani. Stimarle su DL'19/'20 sarebbe leakage: e' il set su cui evaluator.py
misura i router, e l'informazione fluirebbe

    gradi NIST DL'19 -> soglie -> silver qrels -> label -> router
                                                        -> valutato su DL'19

Il canale e' stretto (tre scalari, e la distribuzione marginale dei gradi
non dice nulla su quali query favoriscano BM25 o il denso) ma esiste, e in
una tesi non vuoi doverne discutere la larghezza: vuoi non averlo.

Perche' DL'21/'22 e' il set di calibrazione giusto
--------------------------------------------------
Stesso dominio (passaggi web), stessa scala 0..3, STESSE linee guida per
gli assessor NIST di DL'19/'20 -- quindi la mappatura calibrata li'
trasferisce -- ed e' completamente fuori dal set di valutazione.

L'obiezione ovvia e' quella scritta nel commento di label_generator.py:
"DL'21+ usa MS MARCO v2, i suoi qrel puntano a documenti che il mio indice
non contiene". Vera per la VALUTAZIONE, irrilevante qui: per calibrare non
si recupera niente. Servono solo triple (query, passaggio, grado umano) da
dare in pasto al cross-encoder. L'indice v1 non viene mai toccato.

Costo: ir_datasets deve scaricare la collezione passaggi v2 per risolvere
il testo dei documenti giudicati. Sono diverse decine di GB, una volta
sola. IR_DATASETS_HOME nel tuo .env punta a ./data/ir_datasets, quindi
finisce dentro il repo -- assicurati che sia in .gitignore prima di
lanciare.

Se non vuoi pagare quel download: usa mode="binary" in silver_qrels.py.
Non ha soglie da calibrare, quindi questo file non serve proprio, e passi
comunque da ~1 giudizio per query a ~30, che e' il miglioramento del primo
ordine. I gradi sono un raffinamento del secondo ordine sopra quello.

    # calibra su DL'21, tiene DL'22 come held-out per judge_validation.py
    python data/judge_calibration.py --fit 2021
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.silver_qrels import (DEFAULT_JUDGE, MSMARCO_COLLECTION, N_GRADES,
                               SILVER_DIR, Judge, attach_text, fit_edges,
                               fit_edges_kappa, fit_threshold)

# Annate TREC DL su MS MARCO v2. Tutte con giudizi NIST profondi e graduati
# 0..3, prodotti con le stesse linee guida di DL'19/'20.
DL_V2 = {
    2021: "msmarco-passage-v2/trec-dl-2021/judged",
    2022: "msmarco-passage-v2/trec-dl-2022/judged",
    2023: "msmarco-passage-v2/trec-dl-2023/judged",
}

CORPUS_V2 = "msmarco-passage-v2"

# Annate TREC DL su MS MARCO v1, cioe' la collezione che hai gia' su disco:
# nessun download. Sono pero' anche il set di valutazione di evaluator.py,
# quindi calibrare qui REINTRODUCE il canale di leakage che calibrare su v2
# eliminava. Se le usi, vedi la nota in fondo a questo docstring.
DL_V1 = ("dl19", "dl20")

SOURCES = DL_V1 + tuple(str(y) for y in DL_V2)


def load_dl_v1(name):
    """Topic e qrel NIST di DL'19/'20, come li carica label_generator."""
    import pyterrier as pt
    from data.dataset_loader import load_msmarco_queries, load_msmarco_qrels
    from data.label_generator import IRDS_SPLITS, MSMARCO_DIR, SPLITS

    if name in SPLITS:
        queries_file, qrels_file, sep, _ = SPLITS[name]
        topics = load_msmarco_queries(MSMARCO_DIR / queries_file)
        qrels = load_msmarco_qrels(MSMARCO_DIR / qrels_file, sep=sep)
    else:
        ds = pt.get_dataset(IRDS_SPLITS[name][0])
        topics, qrels = ds.get_topics(), ds.get_qrels()
    topics = topics[topics["qid"].isin(set(qrels["qid"].unique()))]
    return topics, qrels


def load_judged_pairs_v1(name, collection_path=MSMARCO_COLLECTION,
                         max_per_query=None, seed=42):
    """
    Triple (query, passaggio, grado NIST) di DL'19/'20. Nessun retrieval e
    nessun download: i documenti sono quelli gia' poolati dal NIST, e il
    testo si risolve in streaming da collection.tsv.
    """
    topics, qrels = load_dl_v1(name)
    pairs = (qrels[["qid", "docno", "label"]]
             .rename(columns={"label": "nist_label"})
             .astype({"nist_label": int}))
    print(f"{name}: {pairs['qid'].nunique()} topic, {len(pairs)} giudizi "
          f"({len(pairs) / max(pairs['qid'].nunique(), 1):.0f} per topic)")

    if max_per_query:
        pairs = (pairs.groupby("qid", group_keys=False)
                      .apply(lambda g: g.sample(min(len(g), max_per_query),
                                                random_state=seed)))
        print(f"  sottocampionati a {len(pairs)} giudizi")

    return attach_text(pairs, topics, collection_path, strict=False)


def load_judged_pairs(source, max_per_query=None, seed=42):
    """Dispatcher: 'dl19'/'dl20' -> collezione v1 locale; 2021/2022/2023 ->
    MS MARCO v2 via ir_datasets (richiede il download)."""
    if str(source) in DL_V1:
        return load_judged_pairs_v1(str(source), max_per_query=max_per_query, seed=seed)
    return load_judged_pairs_v2(int(source), max_per_query=max_per_query, seed=seed)


def load_judged_pairs_v2(year, max_per_query=None, seed=42):
    """
    Tutte le triple (query, passaggio, grado NIST) di un'annata DL v2.

    Nessun retrieval: i documenti sono quelli che il NIST ha gia' poolato e
    giudicato, e il loro testo viene risolto per docno dal docstore di
    ir_datasets.

    :param max_per_query: sottocampiona i giudizi per query. DL'22 e '23
        sono poolati molto in profondita' (centinaia di giudizi per topic),
        e per stimare tre soglie non serve giudicarli tutti.
    """
    import ir_datasets

    ds = ir_datasets.load(DL_V2[year])
    queries = {q.query_id: q.text for q in ds.queries_iter()}

    qrels = pd.DataFrame([(q.query_id, q.doc_id, int(q.relevance))
                          for q in ds.qrels_iter()],
                         columns=["qid", "docno", "nist_label"])
    print(f"DL'{year}: {qrels['qid'].nunique()} topic, {len(qrels)} giudizi "
          f"({len(qrels) / max(qrels['qid'].nunique(), 1):.0f} per topic)")

    if max_per_query:
        qrels = (qrels.groupby("qid", group_keys=False)
                      .apply(lambda g: g.sample(min(len(g), max_per_query),
                                                random_state=seed)))
        print(f"  sottocampionati a {len(qrels)} giudizi")

    store = ir_datasets.load(CORPUS_V2).docs_store()
    docs = store.get_many(qrels["docno"].unique().tolist())

    qrels["query"] = qrels["qid"].map(queries)
    qrels["text"] = qrels["docno"].map(lambda d: getattr(docs.get(d), "text", None))

    missing = int(qrels["text"].isna().sum())
    if missing:
        print(f"  ATTENZIONE: {missing} documenti giudicati senza testo, scartati")
        qrels = qrels[qrels["text"].notna()]
    if qrels["query"].isna().any():
        raise ValueError("qrels con qid non presente fra le query del dataset")
    return qrels.reset_index(drop=True)


def calibrate(source, judge=None, max_per_query=None, n_grades=N_GRADES):
    """Restituisce (edges, dataframe dei giudizi con la colonna ce_score)."""
    pairs = load_judged_pairs(source, max_per_query=max_per_query)
    judge = judge or Judge()
    pairs["ce_score"] = judge.score(pairs["query"], pairs["text"])

    dist = np.bincount(np.clip(pairs["nist_label"], 0, n_grades - 1),
                       minlength=n_grades) / len(pairs)
    print(f"  distribuzione gradi NIST: "
          + ", ".join(f"{g}={p:.3f}" for g, p in enumerate(dist)))

    # (1) quantile matching: riproduce l'istogramma del set di fit. Fragile
    #     quando il set di applicazione ha proporzioni diverse.
    edges_q = fit_edges(pairs["ce_score"], pairs["nist_label"], n_grades=n_grades)
    print("  soglie quantile: " + ", ".join(f"{e:.4f}" for e in edges_q))

    # (2) massimizzazione della kappa: ottimizza la mappatura punteggio->grado
    #     invece della forma della distribuzione. E' quella da usare.
    edges_k, kappa = fit_edges_kappa(pairs["ce_score"], pairs["nist_label"],
                                     n_grades=n_grades)
    print("  soglie kappa:    " + ", ".join(f"{e:.4f}" for e in edges_k)
          + f"   (kappa in-sample {kappa:.3f})")

    # (3) soglia binaria calibrata: UN solo scalare, quindi il canale di
    #     leakage piu' stretto possibile e il trasferimento piu' robusto.
    thr, f1 = fit_threshold(pairs["ce_score"], (pairs["nist_label"] >= 2).astype(int))
    print(f"  soglia binaria:  {thr:.4f}   (F1 in-sample {f1:.3f}, "
          f"contro la naturale 0.5)")

    return {"edges": [float(e) for e in edges_q],
            "edges_kappa": [float(e) for e in edges_k],
            "kappa_in_sample": float(kappa),
            "threshold": float(thr),
            "threshold_f1_in_sample": float(f1)}, pairs


def main():
    p = argparse.ArgumentParser(
        description="Stima le soglie score->grado su una annata TREC DL v2")
    p.add_argument("--fit", default="2021", choices=SOURCES,
                   help="set su cui calibrare. dl19/dl20 usano la collezione v1 "
                        "locale (nessun download) ma sono il set di valutazione, "
                        "quindi reintroducono leakage; 2021/2022/2023 sono puliti "
                        "ma richiedono il download di MS MARCO v2. Lascia sempre "
                        "un set held-out per judge_validation.py")
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--max-per-query", type=int, default=None,
                   help="sottocampiona i giudizi per topic (utile su DL'22/'23)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(SILVER_DIR / "grade_edges.json"))
    args = p.parse_args()

    judge = Judge(args.judge, device=args.device, batch_size=args.batch_size)
    cal, pairs = calibrate(args.fit, judge, max_per_query=args.max_per_query)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({
            **cal,
            "judge": args.judge,
            "fitted_on": DL_V2.get(int(args.fit)) if args.fit.isdigit() else args.fit,
            "n_pairs": int(len(pairs)),
            "n_topics": int(pairs["qid"].nunique()),
            # Riportare queste due distribuzioni in tesi: sono la prova che
            # la calibrazione e' quantile matching e nient'altro.
            "nist_grade_distribution": (
                np.bincount(np.clip(pairs["nist_label"], 0, N_GRADES - 1),
                            minlength=N_GRADES) / len(pairs)).round(4).tolist(),
        }, f, indent=2)
    print(f"soglie salvate in {args.out}")

    # Il pool giudicato con gli score serve a judge_validation.py per il
    # controllo a livello di documento senza rifare le inferenze.
    cache = SILVER_DIR / f"calibration_pairs_{args.fit}.parquet"
    pairs.drop(columns=["text"]).to_parquet(cache, index=False)
    print(f"coppie giudicate salvate in {cache}")


if __name__ == "__main__":
    main()
