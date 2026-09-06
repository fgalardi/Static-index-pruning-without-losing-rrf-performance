"""
Silver qrels: giudizi densi prodotti da un cross-encoder sull'UNIONE delle
top-k dei due retriever fra cui il router deve scegliere.

Perche' esiste questo modulo
----------------------------
I qrel di MS MARCO train/dev hanno ~1.07 giudizi per query, binari. Con un
solo documento giudicato d*, nDCG@10 collassa a 1/log2(rank(d*)+1): una
funzione a 11 gradini di UN SOLO numero. Gli altri 18 documenti nelle due
top-10 non entrano nel calcolo. Ne discendono due difetti distinti:

  (1) VARIANZA. Il gap fra i due sistemi e' una stima con n=1 di una
      quantita' continua, e la discretizzazione distrugge la magnitudine
      (rank 1 vs rank 2 produce lo stesso gap sia quando il denso e'
      enormemente meglio sia quando e' appena meglio).

  (2) BUCHI, ed e' il difetto grave. Se il denso recupera cinque
      near-duplicate del passaggio giudicato ma non d* stesso, prende 0 e
      la label dice "bm25" con gap 0.5 -- mentre l'utente ha ricevuto
      cinque risposte corrette ai primi cinque posti. Questo rumore NON e'
      casuale: e' una funzione della densita' di duplicati della risposta
      nel corpus, che e' a sua volta predicibile dal testo della query.
      Il classificatore la impara, ed e' il bersaglio sbagliato. Rumore
      casuale costa dati; rumore strutturato costa il target.

Giudicare l'unione cura entrambi:

  - i buchi spariscono per costruzione, non statisticamente: nessun
    documento recuperato puo' prendere 0 per il solo fatto di non essere
    stato giudicato, perche' ogni documento recuperato viene giudicato;
  - la distorsione e' simmetrica: stesso giudice sugli output di entrambi
    i sistemi, quindi nessuno dei due e' penalizzato per "recuperare
    diversamente" dal processo che genero' i qrel originali;
  - la varianza crolla: da un indicatore singolo a una somma su ~30
    giudizi.

E in piu' rende la label di training commensurabile con quella di test:
DL'19/'20 usa giudizi poolati e profondi, che e' esattamente cio' che
questo modulo ricostruisce in piccolo.

Perche' l'UNIONE e non semplicemente "piu' documenti"
-----------------------------------------------------
E' il set minimo sufficiente. Qualsiasi documento fuori dall'unione delle
due top-10 sta a rango > 10 per entrambi i sistemi, quindi contribuisce 0
al DCG@10 di entrambi: giudicarlo non puo' cambiare ne' il gap ne' la
label. E' la logica del pooling TREC applicata a due soli sistemi.

Due modalita' di graduazione
----------------------------
mode="binary" (DEFAULT). Rilevante / non rilevante alla soglia naturale del
    modello. I cross-encoder di reranking sono addestrati con obiettivo
    BINARIO, quindi il loro logit ha uno zero principiato: non c'e' niente
    da stimare, zero parametri, zero contatto con qualunque set di
    valutazione. Passi comunque da 1 giudizio per query a ~30, quindi i
    buchi muoiono lo stesso -- che e' il difetto del primo ordine.

mode="graded". Gradi 0..3 come i qrel NIST, via soglie stimate per quantile
    matching (vedi fit_edges). Piu' espressivo per i soft target, ma
    richiede un set con giudizi umani su cui calibrare. Quel set NON deve
    essere quello di valutazione: vedi data/judge_calibration.py, che
    calibra su TREC DL'21/'22 (MS MARCO v2) lasciando DL'19/'20 intatto.

Nota sull'IDCG: calcolarlo sul pool invece che sull'intero corpus gonfia
nDCG per entrambi i sistemi, ma e' un divisore COMUNE, quindi non puo'
cambiare il segno del gap. La label hard e' insensibile a questa scelta;
solo la magnitudine del soft target ne risente.
"""
import argparse
import csv
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from retrieval.bm25_retriever import BM25Retriever
from retrieval.biencoder_retriever import BiEncoderRetriever

# Reranker forte con mix di training DIVERSO da MS MARCO: condivide meno
# bias induttivo col retriever denso E5, che e' la principale obiezione
# metodologica a questo approccio ("il giudice premia i passaggi che lo
# studente pesca"). Su una 4090 in fp16 giudica ~1.6M coppie in circa
# un'ora, e lo fai una volta sola perche' gli score vengono cachati:
# non c'e' motivo di ripiegare sul MiniLM piu' veloce e piu' co-biased.
DEFAULT_JUDGE = "BAAI/bge-reranker-large"

# Alternativa veloce (~22M parametri, pochi minuti invece di un'ora) se
# serve un giro di prova. Addestrato su MS MARCO: usalo come CONTROLLO in
# judge_validation.py, non come giudice di produzione.
FAST_JUDGE = "cross-encoder/ms-marco-MiniLM-L-6-v2"

MSMARCO_DIR = Path("/data/collections/MSMARCO/passage")
MSMARCO_COLLECTION = MSMARCO_DIR / "collection.tsv"

# Profondita' del pool. Pescare a 20 invece che a 10 NON cambia le top-10
# (sono prefissi dello stesso ranking), quindi le label restano quelle di
# nDCG@10; ti tieni pero' il margine per calcolare nDCG@20 e recall senza
# dover rigiudicare.
POOL_K = 20

N_GRADES = 4          # 0..3, la scala dei qrel NIST del TREC DL

SILVER_DIR = Path("./artifacts/silver")


# ---------------------------------------------------------------------------
# 1. pool
# ---------------------------------------------------------------------------

def build_pool(queries_df, bm25=None, biencoder=None, k=POOL_K):
    """
    Unione delle top-k dei due sistemi, deduplicata per (qid, docno).

    :param bm25/biencoder: oggetti retriever, non transformer. Passali gia'
        costruiti se li riusi dopo, cosi' indice e modello si caricano una
        volta sola.
    """
    bm25 = bm25 or BM25Retriever()
    biencoder = biencoder or BiEncoderRetriever()

    runs = [bm25.retriever(k).transform(queries_df),
            biencoder.retriever(k).transform(queries_df)]

    pool = (pd.concat([r[["qid", "docno"]] for r in runs], ignore_index=True)
              .drop_duplicates(ignore_index=True))
    per_query = len(pool) / max(queries_df["qid"].nunique(), 1)
    print(f"  pool: {len(pool)} coppie (qid, docno), {per_query:.1f} per query")
    return pool


# ---------------------------------------------------------------------------
# 2. testo
# ---------------------------------------------------------------------------

def attach_text(pool, queries_df, collection_path=MSMARCO_COLLECTION,
                chunksize=500_000, strict=True):
    """
    Aggancia il testo dei passaggi e la query ORIGINALE.

    Il testo serve solo per i docno finiti nel pool, quindi si fa un solo
    passaggio in streaming su collection.tsv invece di tenere in RAM tutti
    gli 8.8M passaggi.

    TRAPPOLA, e costa un pomeriggio se ci caschi: la query va ripresa da
    queries_df, MAI dal run. BM25Retriever.retriever() e'
    `pt.rewrite.tokenise() >> Retriever(...)`, e pt.rewrite.tokenise()
    SOVRASCRIVE la colonna `query` con la versione tokenizzata da Terrier
    (stopword rimosse, stemming Porter); l'originale finisce in `query_0`.
    Dare "much cost root canal" al cross-encoder invece di "how much does a
    root canal cost" gli toglie forma interrogativa, negazioni e
    preposizioni -- cioe' esattamente cio' su cui basa il giudizio -- e lo
    fa in silenzio, senza errori.

    quoting=QUOTE_NONE e' deliberato: i passaggi MS MARCO contengono
    virgolette, e col quoting di default di pandas un passaggio che inizia
    per '"' viene interpretato come campo quotato e il parsing slitta.
    """
    wanted = set(pool["docno"])
    keep = []
    for chunk in pd.read_csv(collection_path, sep="\t", names=["docno", "text"],
                             dtype=str, chunksize=chunksize,
                             quoting=csv.QUOTE_NONE, on_bad_lines="warn"):
        hit = chunk[chunk["docno"].isin(wanted)]
        if len(hit):
            keep.append(hit)

    texts = (pd.concat(keep, ignore_index=True) if keep
             else pd.DataFrame(columns=["docno", "text"], dtype=str))

    out = (pool.merge(texts, on="docno", how="left")
               .merge(queries_df[["qid", "query"]].drop_duplicates("qid"),
                      on="qid", how="left"))

    # Fallire rumorosamente: un merge che non aggancia (tipicamente perche'
    # docno o qid hanno dtype diversi sui due lati) produce NaN che il
    # cross-encoder trasforma in punteggi arbitrari, senza sollevare nulla.
    n_no_text, n_no_query = int(out["text"].isna().sum()), int(out["query"].isna().sum())
    if not strict and n_no_text and not n_no_query:
        # I qrel poolati possono citare docno che la collezione locale non
        # contiene; scartarli e' corretto. Un pool costruito dai nostri
        # stessi run invece non puo' averne, e li' strict resta True.
        print(f"  ATTENZIONE: {n_no_text} documenti giudicati senza testo, scartati")
        return out[out["text"].notna()].reset_index(drop=True)
    if n_no_text or n_no_query:
        raise ValueError(
            f"{n_no_text} docno senza testo e {n_no_query} qid senza query dopo il "
            f"merge. Controlla i dtype: pool docno={pool['docno'].dtype}, "
            f"collection docno={texts['docno'].dtype if len(texts) else 'vuota'}, "
            f"pool qid={pool['qid'].dtype}, queries qid={queries_df['qid'].dtype}.")
    return out


# ---------------------------------------------------------------------------
# 3. giudice
# ---------------------------------------------------------------------------

class Judge:
    """Cross-encoder congelato. Non viene mai addestrato, qui."""

    def __init__(self, model_name=DEFAULT_JUDGE, device="cuda", max_length=512,
                 batch_size=128, fp16=True):
        self.model_name = model_name
        self.device = device
        self.max_length = max_length
        self.batch_size = batch_size
        self.fp16 = fp16
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import CrossEncoder
            kwargs = dict(max_length=self.max_length, device=self.device)
            if self.fp16:
                import torch
                try:
                    self._model = CrossEncoder(
                        self.model_name,
                        model_kwargs={"torch_dtype": torch.float16}, **kwargs)
                except TypeError:
                    # sentence-transformers piu' vecchi non accettano model_kwargs
                    self._model = CrossEncoder(self.model_name, **kwargs)
                    self._model.model.half()
            else:
                self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def score(self, queries, texts):
        """
        Le coppie vengono ordinate per lunghezza del passaggio prima di
        essere predette e rimesse in ordine dopo: col padding dinamico
        questo riduce parecchio il lavoro sprecato, visto che i passaggi
        MS MARCO hanno lunghezze molto disomogenee.
        """
        queries, texts = list(queries), list(texts)
        order = np.argsort([len(t) for t in texts], kind="stable")
        pairs = [(queries[i], texts[i]) for i in order]

        scores = np.asarray(self.model.predict(pairs, batch_size=self.batch_size,
                                               show_progress_bar=True), dtype=float)
        restored = np.empty_like(scores)
        restored[order] = scores
        return restored


def judge_pool(pool, judge=None, cache_path=None):
    """Aggiunge la colonna ce_score. Con cache_path gli score vengono
    salvati e riusati: servono per iterare sulla graduazione senza
    ricalcolare milioni di inferenze."""
    if cache_path and Path(cache_path).exists():
        print(f"  score dal cache: {cache_path}")
        return pd.read_parquet(cache_path)

    out = pool.copy()
    out["ce_score"] = (judge or Judge()).score(out["query"], out["text"])

    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        # Il testo non viene salvato: e' il grosso del peso e si riaggancia
        # in streaming quando serve.
        out.drop(columns=["text"]).to_parquet(cache_path, index=False)
        print(f"  score salvati in {cache_path}")
    return out


# ---------------------------------------------------------------------------
# 4. graduazione
# ---------------------------------------------------------------------------

def natural_threshold(scores, override=None):
    """
    Lo zero naturale del modello. I cross-encoder di reranking hanno
    num_labels=1 e obiettivo binario: la soglia principiata e' il logit 0.

    Alcune versioni di sentence-transformers applicano una sigmoide di
    default, altre no, e la differenza non e' documentata in modo stabile.
    Invece di dipendere dalla versione, si guarda il range osservato: se sta
    tutto in [0,1] la sigmoide e' gia' stata applicata e la soglia e' 0.5.
    """
    if override is not None:
        return float(override)
    s = np.asarray(scores, dtype=float)
    return 0.5 if (s.min() >= 0.0 and s.max() <= 1.0) else 0.0


def fit_edges(ce_scores, reference_labels, n_grades=N_GRADES):
    """
    Soglie score -> grado per QUANTILE MATCHING: scelte in modo che la
    distribuzione dei gradi silver riproduca quella dei gradi umani di
    riferimento.

    Invariante a qualunque trasformazione monotona degli score (sigmoide o
    no), perche' i quantili lo sono. Sono n_grades-1 scalari: e' l'unica
    cosa che questo approccio stima da giudizi umani, ed e' il motivo per
    cui il set di calibrazione deve essere disgiunto da quello di
    valutazione.
    """
    ref = np.clip(np.asarray(reference_labels, dtype=int), 0, n_grades - 1)
    counts = np.bincount(ref, minlength=n_grades)[:n_grades]
    cuts = np.cumsum(counts / counts.sum())[:-1]
    return np.quantile(np.asarray(ce_scores, dtype=float), cuts)


def fit_threshold(ce_scores, binary_labels, n_candidates=400):
    """
    UNA soglia binaria, scelta massimizzando l'F1 sulla classe rilevante.

    Serve perche' l'assunzione dietro natural_threshold() -- "il modello e'
    addestrato con obiettivo binario, quindi il suo zero e' la frontiera di
    rilevanza" -- e' risultata empiricamente falsa: lo zero e' calibrato
    sulla distribuzione di training del reranker (positivi ~50%), non su un
    pool TREC dove i rilevanti sono il 15%. Alla soglia naturale il giudice
    sovrastima i rilevanti.

    Un solo scalare invece di tre: e' il riassunto piu' grossolano possibile
    della calibrazione, quindi e' anche quello che trasferisce meglio fra
    collezioni con distribuzioni di rilevanza diverse.
    """
    from sklearn.metrics import f1_score

    s = np.asarray(ce_scores, dtype=float)
    y = np.asarray(binary_labels, dtype=int)
    candidates = np.quantile(s, np.linspace(0.01, 0.99, n_candidates))
    scores = [f1_score(y, (s > t).astype(int), zero_division=0) for t in candidates]
    best = int(np.argmax(scores))
    return float(candidates[best]), float(scores[best])


def fit_edges_kappa(ce_scores, reference_labels, n_grades=N_GRADES, n_grid=120,
                    rounds=3):
    """
    Soglie che massimizzano la kappa di Cohen a pesi quadratici, invece di
    riprodurre la distribuzione dei gradi del set di fit.

    Il quantile matching allinea l'ISTOGRAMMA, ed e' fragile esattamente
    quando il set di applicazione ha proporzioni diverse da quello di fit --
    che e' il caso qui: DL'19 ha il 19.5% di grado 2, DL'20 il 9.0%, e
    MS MARCO dev una terza proporzione ignota. Questo criterio ottimizza
    invece la MAPPATURA punteggio -> grado, che e' la cosa che vorresti
    davvero trasferisse.

    Ricerca per coordinate a partire dalle soglie quantile, che sono un
    punto di partenza gia' ragionevole. Le soglie restano ordinate per
    costruzione.
    """
    from sklearn.metrics import cohen_kappa_score

    s = np.asarray(ce_scores, dtype=float)
    y = np.clip(np.asarray(reference_labels, dtype=int), 0, n_grades - 1)
    grid = np.quantile(s, np.linspace(0.01, 0.99, n_grid))

    edges = np.asarray(fit_edges(s, y, n_grades), dtype=float)
    best = cohen_kappa_score(y, np.digitize(s, edges), weights="quadratic")

    for _ in range(rounds):
        improved = False
        for i in range(len(edges)):
            lo = edges[i - 1] if i > 0 else -np.inf
            hi = edges[i + 1] if i + 1 < len(edges) else np.inf
            for c in grid[(grid > lo) & (grid < hi)]:
                trial = edges.copy(); trial[i] = c
                k = cohen_kappa_score(y, np.digitize(s, trial), weights="quadratic")
                if k > best:
                    best, edges, improved = k, trial, True
        if not improved:
            break
    return edges, float(best)


def to_qrels(pool, mode="binary", edges=None, threshold=None):
    """
    qrels in formato PyTerrier: qid, docno, label.

    Le righe con grado 0 restano nel dataframe. Numericamente e'
    indifferente (pytrec_eval tratta i mancanti come 0), ma cosi' il file
    documenta l'intero pool giudicato, che e' quello che serve per
    riprodurre l'esperimento.
    """
    out = pool.copy()
    if mode == "binary":
        thr = natural_threshold(out["ce_score"], threshold)
        out["label"] = (out["ce_score"] > thr).astype(int)
        print(f"  soglia binaria {thr:.3f}: "
              f"{int(out['label'].sum())}/{len(out)} rilevanti "
              f"({out['label'].mean():.1%})")
    elif mode == "graded":
        if edges is None:
            raise ValueError(
                "mode='graded' richiede le soglie: falle stimare da "
                "data/judge_calibration.py su DL'21/'22, non sul set di "
                "valutazione.")
        out["label"] = np.digitize(out["ce_score"], np.asarray(edges, dtype=float))
        print("  gradi: " + out["label"].value_counts().sort_index().to_string().replace("\n", ", "))
    else:
        raise ValueError(f"mode sconosciuto {mode!r}, usa 'binary' o 'graded'")
    return out[["qid", "docno", "label"]]


# ---------------------------------------------------------------------------
# 5. pipeline completa
# ---------------------------------------------------------------------------

def build_silver_qrels(queries_df, bm25=None, biencoder=None, judge=None,
                       collection_path=MSMARCO_COLLECTION, pool_k=POOL_K,
                       mode="binary", edges=None, cache_path=None, threshold=None):
    """pool -> testo -> giudizio -> qrels. Restituisce (silver_qrels, pool)."""
    if cache_path and Path(cache_path).exists():
        # Il cache contiene gia' qid, docno e ce_score: niente retrieval,
        # niente streaming della collezione, niente inferenze. E' quello che
        # rende gratuito iterare sulla graduazione.
        print(f"  pool + score dal cache: {cache_path}")
        pool = pd.read_parquet(cache_path)
    else:
        pool = build_pool(queries_df, bm25, biencoder, k=pool_k)
        pool = attach_text(pool, queries_df, collection_path)
        pool = judge_pool(pool, judge, cache_path=cache_path)
    return to_qrels(pool, mode=mode, edges=edges, threshold=threshold), pool


def generate_labels_silver(queries_df, epsilon, bm25=None, biencoder=None,
                           judge=None, collection_path=MSMARCO_COLLECTION,
                           pool_k=POOL_K, mode="binary", edges=None,
                           cache_path=None, threshold=None):
    """
    Il gemello di data.label_generator.generate_labels, con i silver qrels
    al posto dei qrel originali.

    label_generator NON viene modificato: la sua generate_labels accetta gia'
    un qrels_df come parametro, quindi il filtro epsilon, il pivot e la
    costruzione della label restano definiti in un posto solo e non possono
    divergere fra le due versioni.
    """
    from data.label_generator import generate_labels

    bm25 = bm25 or BM25Retriever()
    biencoder = biencoder or BiEncoderRetriever()

    silver, _ = build_silver_qrels(queries_df, bm25, biencoder, judge,
                                   collection_path, pool_k, mode, edges,
                                   cache_path, threshold)
    return generate_labels(queries_df, silver, epsilon,
                           bm25=bm25, biencoder=biencoder)


def load_calibration(path):
    """L'intero file di calibrazione: soglie quantile, soglie kappa, soglia
    binaria. Ritorna un dict vuoto se il file non esiste."""
    import json
    if not Path(path).exists():
        return {}
    with open(path) as f:
        return json.load(f)


def load_edges(path, objective="kappa"):
    """Soglie graduate. objective='kappa' preferisce quelle robuste allo
    shift, con fallback su quelle quantile se il file e' di un run vecchio."""
    cal = load_calibration(path)
    if objective == "kappa" and cal.get("edges_kappa"):
        return cal["edges_kappa"]
    return cal["edges"]


def main():
    from data.dataset_loader import load_msmarco_queries, load_msmarco_qrels
    from data.label_generator import EPSILON, SPLITS

    p = argparse.ArgumentParser(
        description="Rigenera le label di uno split con i silver qrels")
    p.add_argument("split", choices=list(SPLITS),
                   help="split MS MARCO da rietichettare (tipicamente: dev)")
    p.add_argument("--mode", default="binary", choices=("binary", "graded"))
    p.add_argument("--edges", default=str(SILVER_DIR / "grade_edges.json"),
                   help="file di calibrazione (soglie graduate e binaria)")
    p.add_argument("--objective", default="kappa", choices=("kappa", "quantile"),
                   help="quali soglie graduate usare dal file di calibrazione")
    p.add_argument("--judge", default=DEFAULT_JUDGE)
    p.add_argument("--fast-judge", action="store_true",
                   help=f"scorciatoia per --judge {FAST_JUDGE}")
    p.add_argument("--pool-k", type=int, default=POOL_K)
    p.add_argument("--epsilon", type=float, default=EPSILON)
    p.add_argument("--sample", type=int, default=0,
                   help="sottocampiona le query PRIMA di giudicare (0 = tutte). "
                        "Il costo del giudice e' lineare nelle query: su 'train' "
                        "(500k query x ~30 documenti = 15M coppie) sottocampionare "
                        "a 100k allinea il costo a quello che feature_extractor "
                        "campiona comunque di default.")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=None,
                   help="parquet di output (default: ./labeled_queries_<split>_silver.parquet)")
    args = p.parse_args()

    queries_file, qrels_file, qrels_sep, _ = SPLITS[args.split]
    queries_df = load_msmarco_queries(MSMARCO_DIR / queries_file)
    qrels_df = load_msmarco_qrels(MSMARCO_DIR / qrels_file, sep=qrels_sep)

    # Stesso filtro di label_generator: solo query con almeno un giudizio
    # originale. Non e' strettamente necessario coi silver qrels, ma tiene
    # il confronto silver-vs-originale sulle STESSE query.
    queries_df = queries_df[queries_df["qid"].isin(set(qrels_df["qid"].unique()))]
    print(f"{args.split}: {len(queries_df)} query giudicate")

    if args.sample and len(queries_df) > args.sample:
        # Campionamento non stratificato: la label non esiste ancora, e'
        # esattamente quello che stiamo per costruire.
        queries_df = queries_df.sample(args.sample, random_state=42)
        print(f"  sottocampionate a {len(queries_df)} query")

    name = FAST_JUDGE if args.fast_judge else args.judge
    judge = Judge(name, device=args.device, batch_size=args.batch_size)
    cal = load_calibration(args.edges)
    edges = load_edges(args.edges, args.objective) if args.mode == "graded" else None
    # In binario si usa la soglia calibrata se c'e': quella "naturale" e'
    # risultata sbagliata sui pool TREC.
    threshold = cal.get("threshold") if args.mode == "binary" else None
    if args.mode == "binary":
        print("  soglia binaria: "
              + (f"calibrata {threshold:.4f}" if threshold is not None
                 else "naturale (nessuna calibrazione nel file)"))

    cache = SILVER_DIR / f"pool_{args.split}_{name.replace('/', '_')}_k{args.pool_k}.parquet"
    labeled = generate_labels_silver(queries_df, args.epsilon, judge=judge,
                                     pool_k=args.pool_k, mode=args.mode,
                                     edges=edges, threshold=threshold,
                                     cache_path=str(cache))

    out = args.out or f"./labeled_queries_{args.split}_silver.parquet"
    labeled.to_parquet(out, index=False)
    print(f"  tenute {len(labeled)} query etichettate -> {out}")
    print(labeled["label"].value_counts().to_string())


if __name__ == "__main__":
    main()
