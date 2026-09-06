"""
Con label PULITE, il segnale di routing esiste?

Questa e' la domanda che decide se vale la pena ricostruire le label, e ha
una risposta molto piu' economica di tutta la pipeline dei silver qrels.

Il ragionamento
---------------
I silver qrels servono a togliere rumore dalle label. Ma togliere rumore ha
senso solo se il collo di bottiglia ERANO le label. Se il segnale di routing
non esiste, label piu' pulite non possono fabbricarlo: un giudice migliore
non crea informazione che nei dati non c'e'.

E un set con label pulite ce l'hai gia' su disco: DL'19 + DL'20, 87 topic
con giudizi NIST profondi, graduati, umani, poolati. Zero cross-encoder,
zero buchi, zero stime con n=1. Sono le label piu' affidabili che avrai mai
in questo progetto.

87 topic sono pochi per ADDESTRARE un router, ma bastano per rispondere alla
domanda binaria "c'e' qualcosa da imparare qui?", che e' tutto quello che
serve per decidere se investire nella pipeline.

Come leggere l'output
---------------------
Il modello va confrontato con DUE riferimenti, non con lo zero:

  maggioranza   il predittore costante "sempre semantic". Con 87 topic e un
                prior sbilanciato, la sua accuratezza e' gia' alta: superarla
                di poco non significa niente.

  permutato     lo STESSO modello, le STESSE feature, le label distrutte.
                E' quanto segna "nessun segnale" su questi dati, e cattura
                anche l'overfitting che 32 feature su 87 righe producono
                comunque. Il modello vero deve battere QUESTO, non la
                maggioranza.

Con n=87 una singola cross-validation e' rumore, quindi si ripete 10 volte
con partizioni diverse e si guarda la distribuzione. La riga che conta e'
"vittorie su 10 ripetizioni": se il modello vero batte il controllo
permutato 5 volte su 10, e' una monetina.

    python evaluation/clean_label_probe.py
    python evaluation/clean_label_probe.py --model logreg
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from data.feature_groups import encode_labels, feature_columns

CLEAN_FEATURES = ["./features_dl19.parquet", "./features_dl20.parquet"]
# Le feature non portano ndcg_bm25/ndcg_semantic se sono state estratte
# prima che label_generator iniziasse a scriverli. Si riprendono da qui su
# qid: sono gli stessi topic e gli stessi qrel NIST.
CLEAN_LABELS = ["./labeled_queries_dl19.parquet", "./labeled_queries_dl20.parquet"]
SEED = 42
N_SPLITS, N_REPEATS = 5, 10


def build_model(kind):
    """
    Modelli DELIBERATAMENTE piccoli: 32 feature su ~70 righe di training per
    fold sono un invito all'overfitting, e un modello grande qui misurerebbe
    la propria capacita' di memorizzare, non il segnale.
    """
    if kind == "xgboost":
        import xgboost as xgb
        # n_jobs=1 di proposito: con ~70 righe per fold il costo di
        # sincronizzare i thread supera di molto quello di costruire gli
        # alberi, e su una macchina con molti core il default -1 rende
        # questo script dieci volte piu' lento del necessario.
        return xgb.XGBClassifier(max_depth=2, n_estimators=50, learning_rate=0.1,
                                 reg_lambda=5.0, random_state=SEED, verbosity=0,
                                 n_jobs=1)
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=1000, C=0.1, random_state=SEED))


def cross_validate(X, y, kind, shuffle_labels=False, gap=None):
    """Ritorna, per ogni ripetizione: accuratezza, macro-F1, AUC e l'nDCG
    effettivamente ottenuto instradando secondo le predizioni."""
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import RepeatedStratifiedKFold

    rng = np.random.default_rng(SEED)
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=N_REPEATS,
                                 random_state=SEED)
    rows, fold = [], []

    for i, (tr, te) in enumerate(cv.split(X, y)):
        y_tr = rng.permutation(y[tr]) if shuffle_labels else y[tr]
        m = build_model(kind).fit(X[tr], y_tr)
        pred = m.predict(X[te])
        try:
            proba = m.predict_proba(X[te])[:, 1]
            auc = roc_auc_score(y[te], proba) if len(set(y[te])) > 1 else np.nan
        except Exception:
            auc = np.nan
        # nDCG ottenuto: per ogni query si prende il sistema predetto. E'
        # la metrica che conta davvero -- un router puo' avere accuratezza
        # mediocre e comunque guadagnare nDCG, se sbaglia sulle query dove
        # i due sistemi sono quasi pari.
        ndcg = np.nan
        if gap is not None:
            base = gap["ndcg_semantic"].to_numpy()[te]
            chosen = np.where(pred == 1, base, gap["ndcg_bm25"].to_numpy()[te])
            ndcg = float(chosen.mean())
        fold.append((accuracy_score(y[te], pred),
                     f1_score(y[te], pred, average="macro"), auc, ndcg))

        if (i + 1) % N_SPLITS == 0:            # fine di una ripetizione
            block = np.array(fold, dtype=float)
            # nanmean su una colonna interamente NaN (l'nDCG quando manca)
            # emette RuntimeWarning e restituisce NaN: lo stesso risultato,
            # senza il rumore a schermo.
            rows.append(np.array([np.nanmean(block[:, j]) if not np.all(np.isnan(block[:, j]))
                                  else np.nan for j in range(block.shape[1])]))
            fold = []
    return np.array(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="xgboost", choices=("xgboost", "logreg"))
    args = p.parse_args()

    df = pd.concat([pd.read_parquet(f) for f in CLEAN_FEATURES], ignore_index=True)
    cols = feature_columns(df)
    X = df[cols].to_numpy(dtype=float)
    y = encode_labels(df["label"]).to_numpy()


    has_ndcg = {"ndcg_bm25", "ndcg_semantic"} <= set(df.columns)
    if not has_ndcg and all(os.path.exists(f) for f in CLEAN_LABELS):
        lab = pd.concat([pd.read_parquet(f) for f in CLEAN_LABELS], ignore_index=True)
        if {"ndcg_bm25", "ndcg_semantic"} <= set(lab.columns):
            before = len(df)
            df = df.merge(lab[["qid", "ndcg_bm25", "ndcg_semantic"]], on="qid", how="inner")
            has_ndcg = True
            print(f"nDCG per-query recuperati da labeled_queries_dl19/dl20 "
                  f"({len(df)}/{before} topic agganciati)")
            X = df[cols].to_numpy(dtype=float)
            y = encode_labels(df["label"]).to_numpy()
    gap = df[["ndcg_bm25", "ndcg_semantic"]] if has_ndcg else None

    prior = float((y == 1).mean())
    print(f"{len(df)} topic con label NIST, {len(cols)} feature, modello {args.model}")
    print(f"prior P(semantic) = {prior:.3f}, maggioranza = {max(prior, 1 - prior):.3f}")
    if not has_ndcg:
        print("(features_dl19/dl20 senza colonne ndcg_*: salto l'nDCG ottenuto)")

    real = cross_validate(X, y, args.model, False, gap)
    ctrl = cross_validate(X, y, args.model, True, gap)

    names = ["accuratezza", "macro-F1", "AUC", "nDCG ottenuto"]
    print(f"\n{'':<18}{'vero':>18}{'permutato':>18}{'vittorie':>12}")
    for j, name in enumerate(names):
        if np.all(np.isnan(real[:, j])):
            continue
        wins = int(np.sum(real[:, j] > ctrl[:, j]))
        print(f"{name:<18}{np.nanmean(real[:, j]):>10.3f} ±{np.nanstd(real[:, j]):<6.3f}"
              f"{np.nanmean(ctrl[:, j]):>10.3f} ±{np.nanstd(ctrl[:, j]):<6.3f}"
              f"{wins:>7}/{N_REPEATS}")

    if has_ndcg:
        print(f"\nriferimenti nDCG@10:  sempre-semantic = {df['ndcg_semantic'].mean():.4f}"
              f"   sempre-bm25 = {df['ndcg_bm25'].mean():.4f}"
              f"   oracolo = {np.maximum(df['ndcg_bm25'], df['ndcg_semantic']).mean():.4f}")

    print("\n--- come decidere ---")
    print("vittorie 8-10/10 su AUC o nDCG  -> il segnale c'e': le label ERANO il collo")
    print("                                   di bottiglia, i silver qrels valgono la pena")
    print("vittorie 4-6/10                 -> monetina: il segnale non c'e' nemmeno con")
    print("                                   label umane perfette, e nessun giudice")
    print("                                   sintetico potra' crearlo")


if __name__ == "__main__":
    main()
