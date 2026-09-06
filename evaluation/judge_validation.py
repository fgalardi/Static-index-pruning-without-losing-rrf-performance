"""
Il giudice sintetico e' affidabile? Due controlli, molto diversi fra loro.

CONTROLLO 1 -- accordo a livello di DOCUMENTO, su un'annata TREC DL v2
held-out (default: DL'22, se hai calibrato su DL'21).

    Confronta il grado che il cross-encoder assegna a una coppia (query,
    passaggio) con quello che le ha assegnato un assessor NIST. Non serve
    alcun retrieval, quindi gira interamente su MS MARCO v2 e non tocca
    DL'19/'20 in nessun modo.

    La metrica principale e' lo SPEARMAN fra ce_score grezzo e grado NIST:
    non dipende dalle soglie, quindi misura la qualita' del giudice in se',
    separandola dalla bonta' della calibrazione. Se lo Spearman e' alto ma
    l'accordo esatto e' basso, il giudice ordina bene e sono le soglie a
    essere sbagliate -- ricalibri e basta. Se e' basso lo Spearman, il
    problema e' il giudice e cambiarlo e' l'unica via.

    Qui viene validata anche mode="binary", che e' il default di
    silver_qrels.py e non ha alcuna soglia stimata: il confronto e' contro
    la binarizzazione NIST standard del TREC DL (rilevante = grado >= 2).
    Questo rende la modalita' binaria completamente validata E completamente
    priva di leakage, il che e' il motivo per cui e' il default.

CONTROLLO 2 -- accordo a livello di LABEL DI ROUTING, su DL'19+'20.

    E' la domanda che conta davvero, perche' la label e' cio' che addestra
    il router: partendo dagli stessi due ranking, la label derivata dai
    silver qrels coincide con quella derivata dai giudizi NIST?

    Richiede pero' di far girare BM25 ed E5, quindi si puo' fare SOLO dove
    esistono gli indici v1, cioe' su DL'19/'20 -- che e' il set di
    valutazione di evaluator.py.

    Per questo va trattato come una DIAGNOSTICA RIPORTATA, da girare una
    volta sola alla fine, insieme alla valutazione finale, e mai per
    scegliere niente: ne' le soglie, ne' il giudice, ne' epsilon. Nessuna
    quantita' calcolata qui deve tornare indietro nella pipeline. E' per
    questo che sta dietro un flag esplicito invece di girare di default.

    Come leggere l'accordo: non aspettarti 1.0. L'accordo inter-assessor
    umano in TREC sulla rilevanza binaria sta storicamente intorno al
    70-80%, quindi quello e' il tetto realistico, non il 100%. Il pavimento
    e' l'accordo che otterresti a caso dato il prior delle classi, che lo
    script stampa accanto.

    python evaluation/judge_validation.py --held-out 2022
    python evaluation/judge_validation.py --held-out 2022 --routing-labels
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.judge_calibration import SOURCES, load_judged_pairs
from data.silver_qrels import (DEFAULT_JUDGE, N_GRADES, SILVER_DIR, Judge,
                               build_silver_qrels, load_calibration, load_edges,
                               natural_threshold)

# Binarizzazione standard del TREC DL: per MRR e MAP, NIST considera
# rilevante un passaggio di grado >= 2 (2 = highly relevant, 3 = perfectly
# relevant; 1 = related ma non risponde).
NIST_RELEVANT = 2


def _corr(result):
    """scipy >= 1.9 espone .statistic, le versioni precedenti .correlation."""
    return result.statistic if hasattr(result, "statistic") else result.correlation


def section(title):
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


# ---------------------------------------------------------------------------
# controllo 1: documento
# ---------------------------------------------------------------------------

def dump_disagreements(pairs, edges, n=15, out_path=None):
    """
    Le coppie che NIST giudica perfettamente rilevanti (grado 3) e che il
    giudice mette in fondo alla scala.

    Questa cella della matrice di confusione e' l'unica che NESSUNA soglia
    puo' spiegare: se il punteggio grezzo e' nel quantile piu' basso, non
    esiste calibrazione che lo risollevi. O il giudice sbaglia proprio, o --
    piu' probabile quando la percentuale e' alta come qui -- al giudice e'
    arrivato il testo sbagliato. Leggerne una decina a mano distingue i due
    casi in due minuti, cosa che nessuna metrica aggregata puo' fare.
    """
    silver = np.digitize(pairs["ce_score"], np.asarray(edges, dtype=float))
    worst = pairs[(pairs["nist_label"] == 3) & (silver == 0)].copy()
    worst = worst.sort_values("ce_score")

    print(f"\n{len(worst)} coppie NIST=3 giudicate silver=0. Prime {min(n, len(worst))}:")
    for _, r in worst.head(n).iterrows():
        print("\n" + "-" * 70)
        print(f"qid {r['qid']}  docno {r['docno']}  score {r['ce_score']:.4f}")
        print(f"QUERY: {r['query']!r}")
        print(f"TESTO: {str(r['text'])[:400]!r}")
    if out_path:
        worst.to_parquet(out_path, index=False)
        print(f"\ntutte salvate in {out_path}")
    return worst


def validate_documents(source, judge, edges=None, max_per_query=None):
    from scipy.stats import spearmanr
    from sklearn.metrics import cohen_kappa_score, f1_score, precision_score, recall_score

    pairs = load_judged_pairs(source, max_per_query=max_per_query)
    pairs["ce_score"] = judge.score(pairs["query"], pairs["text"])
    nist = np.clip(pairs["nist_label"].to_numpy(), 0, N_GRADES - 1)

    section(f"CONTROLLO 1 - documento, {source} held-out ({len(pairs)} coppie)")

    # --- senza soglie: la qualita' del giudice in se' -----------------
    rho = _corr(spearmanr(pairs["ce_score"], nist))
    print(f"Spearman(ce_score, grado NIST)      {rho:>8.3f}   <- indipendente dalle soglie")

    # --- binario: valida mode='binary', che non stima nulla -----------
    thr = natural_threshold(pairs["ce_score"])
    silver_bin = (pairs["ce_score"].to_numpy() > thr).astype(int)
    nist_bin = (nist >= NIST_RELEVANT).astype(int)
    prior = max(nist_bin.mean(), 1 - nist_bin.mean())
    print(f"\nmode='binary' (soglia naturale {thr:.3f}, zero parametri stimati)")
    print(f"  accuratezza                       {(silver_bin == nist_bin).mean():>8.3f}"
          f"   (a caso dato il prior: {prior:.3f})")
    print(f"  precision / recall / F1           "
          f"{precision_score(nist_bin, silver_bin, zero_division=0):>8.3f}"
          f"{recall_score(nist_bin, silver_bin, zero_division=0):>9.3f}"
          f"{f1_score(nist_bin, silver_bin, zero_division=0):>9.3f}")

    # --- graduato: valida le soglie calibrate su un'altra annata ------
    if edges is not None:
        silver = np.digitize(pairs["ce_score"], np.asarray(edges, dtype=float))
        exact = (silver == nist).mean()
        within1 = (np.abs(silver - nist) <= 1).mean()
        kappa = cohen_kappa_score(nist, silver, weights="quadratic")
        print(f"\nmode='graded' (soglie calibrate su un'altra annata)")
        print(f"  accordo esatto                    {exact:>8.3f}")
        print(f"  accordo entro +/-1 grado          {within1:>8.3f}")
        print(f"  kappa di Cohen (pesi quadratici)  {kappa:>8.3f}   <- appropriata per scala ordinale")
        print("\n  matrice di confusione (righe NIST, colonne silver):")
        print(pd.crosstab(pd.Series(nist, name="nist"),
                          pd.Series(silver, name="silver")).to_string())
    else:
        print("\nmode='graded' non validato: soglie assenti "
              "(gira prima data/judge_calibration.py, oppure resta su binary)")
    return pairs


# ---------------------------------------------------------------------------
# controllo 2: label di routing
# ---------------------------------------------------------------------------

def _load_dl(name):
    """DL'19 dai file su disco, DL'20 da ir_datasets: come label_generator."""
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
    return topics[topics["qid"].isin(set(qrels["qid"].unique()))], qrels


def validate_routing_labels(judge, edges=None, mode="binary", splits=("dl19", "dl20")):
    """
    ATTENZIONE: gira retrieval su DL'19/'20, cioe' sul set di valutazione.
    Da usare una volta sola, alla fine, come numero da riportare. Nessun
    risultato di questa funzione deve influenzare scelte a monte.
    """
    from scipy.stats import kendalltau
    from data.label_generator import generate_labels
    from retrieval.biencoder_retriever import BiEncoderRetriever
    from retrieval.bm25_retriever import BM25Retriever

    bm25, biencoder = BM25Retriever(), BiEncoderRetriever()
    rows = []

    for name in splits:
        topics, nist_qrels = _load_dl(name)
        cache = SILVER_DIR / f"pool_{name}_{judge.model_name.replace('/', '_')}.parquet"
        silver_qrels, _ = build_silver_qrels(topics, bm25, biencoder, judge,
                                             mode=mode, edges=edges,
                                             cache_path=str(cache))

        # epsilon=0: qui si confrontano TUTTE le query, non solo quelle che
        # sopravvivono al filtro dei quasi-pareggi.
        lab_silver = generate_labels(topics, silver_qrels, 0.0, bm25=bm25, biencoder=biencoder)
        lab_nist = generate_labels(topics, nist_qrels, 0.0, bm25=bm25, biencoder=biencoder)
        m = lab_silver.merge(lab_nist, on="qid", suffixes=("_ag", "_au"))
        m["split"] = name
        rows.append(m)

    m = pd.concat(rows, ignore_index=True)
    gap_silver = m["ndcg_semantic_ag"] - m["ndcg_bm25_ag"]
    gap_nist = m["ndcg_semantic_au"] - m["ndcg_bm25_au"]

    agreement = (m["label_ag"] == m["label_au"]).mean()
    p = (m["label_au"] == "semantic").mean()
    chance = p ** 2 + (1 - p) ** 2          # accordo atteso fra due predittori
                                            # indipendenti con lo stesso prior
    tau = _corr(kendalltau(gap_silver, gap_nist))

    section(f"CONTROLLO 2 - label di routing, {'+'.join(splits)} ({len(m)} query)")
    print(f"accordo sulla label               {agreement:>8.3f}"
          f"   (a caso dato il prior: {chance:.3f})")
    print(f"Kendall tau sul gap di nDCG       {tau:>8.3f}"
          f"   <- se alto, i soft target sono utilizzabili")
    print(f"prior 'semantic' secondo NIST     {p:>8.3f}")
    print("\naccordo per split:")
    print(m.groupby("split")[["label_ag", "label_au"]]
           .apply(lambda g: (g["label_ag"] == g["label_au"]).mean())
           .round(3).to_string())
    return m


def main():
    p = argparse.ArgumentParser(description="Valida il giudice sintetico")
    p.add_argument("--held-out", default="2022", choices=SOURCES,
                   help="set NON usato per calibrare (dl19/dl20 girano sulla "
                        "collezione v1 locale, senza download)")
    p.add_argument("--edges", default=str(SILVER_DIR / "grade_edges.json"))
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--max-per-query", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--objective", default="kappa", choices=("kappa", "quantile"),
                   help="quali soglie graduate validare")
    p.add_argument("--dump-errors", type=int, default=0, metavar="N",
                   help="stampa N coppie NIST=3 giudicate 0, con query e testo "
                        "completo. Serve a capire se e' il giudice a sbagliare o "
                        "se gli sta arrivando il passaggio sbagliato.")
    p.add_argument("--routing-labels", action="store_true",
                   help="esegue anche il CONTROLLO 2, che gira retrieval su "
                        "DL'19/'20. Una volta sola, alla fine.")
    p.add_argument("--mode", default="binary", choices=("binary", "graded"),
                   help="modalita' da validare nel controllo 2")
    args = p.parse_args()

    judge = Judge(args.judge, device=args.device, batch_size=args.batch_size)
    edges, cal = None, load_calibration(args.edges)
    if cal:
        edges = load_edges(args.edges, args.objective)
        print(f"soglie {args.objective} da {args.edges}: "
              + ", ".join(f"{e:.4f}" for e in edges))
        if cal.get("threshold") is not None:
            print(f"soglia binaria calibrata: {cal['threshold']:.4f}")

    pairs = validate_documents(args.held_out, judge, edges,
                               max_per_query=args.max_per_query)

    if args.dump_errors and edges is not None:
        dump_disagreements(pairs, edges, n=args.dump_errors,
                           out_path=str(SILVER_DIR / f"disagreements_{args.held_out}.parquet"))

    if args.routing_labels:
        validate_routing_labels(judge, edges, mode=args.mode)


if __name__ == "__main__":
    main()
