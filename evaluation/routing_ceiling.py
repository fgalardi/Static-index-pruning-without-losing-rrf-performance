"""
How much is query routing worth on this collection, before any model?

The ranking table says the routers do not beat the dense retriever. This
script says what the best conceivable router could have won, and what
predictive power it would need to win it -- neither of which depends on
the models actually trained.

Three quantities, in increasing order of usefulness:

  1. ORACLE HEADROOM. Sum of the positive gaps over the query count: the
     nDCG a router that always picks the winner would add over
     always-semantic. It is an upper bound, and an optimistic one, because
     it picks the winner post hoc on the same measurement it then reports.

  2. BREAK-EVEN PRECISION. Diverting a query to BM25 earns the mean
     winning margin when right and costs the mean losing margin when
     wrong. Those two are not equal, so the precision at which routing
     stops losing money is not 50%:

         p* = mean_loss / (mean_win + mean_loss)

     This single number orders every router in the results table by the
     sign of its gain.

  3. REALISABLE GAIN vs PREDICTIVE POWER. Model (gap, score) as bivariate
     normal. A router that diverts when its score exceeds t gains

         E[gap . 1(score > t)] = mu (1 - Phi(t)) + r sigma phi(t)

     where r is the correlation between score and gap. Maximised over t,
     this maps AUC -> attainable gain, which says whether a given router
     is underperforming or simply delivering what its AUC allows.

  Optionally, 1 and 3 are corrected for MEASUREMENT NOISE. The per-query
  gap is estimated from whichever relevant documents happen to be judged,
  so part of its variance is not a property of the query at all. Given the
  split-half correlation r_sh of the gap (two independent subsamples of
  the qrels), Spearman-Brown gives the reliability rho = 2 r_sh / (1 + r_sh),
  and sigma_true = sigma sqrt(rho). The oracle recomputed on the true gap
  is the headroom that is reachable even in principle.

Run from the project root:

    python -m evaluation.routing_ceiling --labels ./labeled_queries_test.parquet
    python -m evaluation.routing_ceiling --reliability 0.386 \
        --observed ./results/routing_observed.csv

Needs only the labelled parquet -- no index, no model, no GPU.
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau, norm, pearsonr, spearmanr

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))


# --------------------------------------------------------------------------
# The model-free part: everything below reads the gaps and nothing else.
# --------------------------------------------------------------------------

def gap_profile(gap):
    """The two populations the routing decision trades between."""
    win, loss = gap[gap > 0], -gap[gap < 0]
    n = len(gap)
    return {
        "n": n,
        "n_win": len(win), "n_loss": len(loss), "n_tie": int((gap == 0).sum()),
        "mean_win": float(win.mean()) if len(win) else 0.0,
        "mean_loss": float(loss.mean()) if len(loss) else 0.0,
        "median_win": float(win.median()) if len(win) else 0.0,
        "median_loss": float(loss.median()) if len(loss) else 0.0,
        "mu": float(gap.mean()),
        "sigma": float(gap.std(ddof=1)),
        "skew": float(gap.skew()),
        "oracle": float(win.sum() / n) if n else 0.0,
    }


def system_profile(df):
    """
    What the gap is made OF: the two per-query nDCG columns and how
    together they move.

    The correlation between them is the quantity that governs everything
    downstream, and it is worth seeing before the gap itself. Writing
    d = x_bm25 - x_semantic,

        var(d) = s1^2 + s2^2 - 2 r s1 s2

    so the more alike the two systems rank a query, the smaller the spread
    of the target the router is asked to predict -- while each system's own
    measurement error stays where it is. That is the structural reason the
    per-query gap is harder to measure than either per-query nDCG, and why
    its split-half reliability is so much lower than theirs: the shared,
    reliably-measured part of "this query is easy" cancels in the
    subtraction and the errors do not.

    `sd_if_independent` is the same subtraction with r forced to 0. The
    ratio of the two says how much of the target's spread the correlation
    removed.
    """
    x, y = df["ndcg_bm25"].to_numpy(), df["ndcg_semantic"].to_numpy()
    s1, s2 = float(x.std(ddof=1)), float(y.std(ddof=1))
    out = {
        "mean_bm25": float(x.mean()), "sd_bm25": s1,
        "mean_semantic": float(y.mean()), "sd_semantic": s2,
        "zero_bm25": int((x == 0).sum()), "zero_semantic": int((y == 0).sum()),
        # Pearson is the one the variance identity above uses. Spearman and
        # Kendall are there because nDCG is bounded, skewed and piles up at
        # 0, so a single linear coefficient is not to be read alone.
        "pearson": float(pearsonr(x, y).statistic),
        "spearman": float(spearmanr(x, y).statistic),
        "kendall": float(kendalltau(x, y).statistic),
        "sd_gap": float((x - y).std(ddof=1)),
        "sd_if_independent": float(np.hypot(s1, s2)),
    }
    return out


def label_distribution(df):
    """Counts and shares of the routing labels, or None if unlabelled.

    Reported because every classification figure in the thesis is read
    against this prior: accuracy, the 0.5 of argmax, and the balanced class
    weights all mean something different at 50/50 than at 58/42. Note this
    is the distribution AFTER label_generator dropped the near-ties inside
    the epsilon band, so it is the prior of the training task, not of the
    collection.
    """
    if "label" not in df.columns:
        return None
    counts = df["label"].value_counts()
    return pd.DataFrame({"n": counts, "share": counts / len(df)})


def break_even_precision(p):
    """
    Precision at which diverting stops costing nDCG.

    Not 0.5 unless the two margins happen to be equal: a wrong diversion
    costs mean_loss while a right one earns mean_win, so the threshold
    tilts towards whichever side is larger.
    """
    total = p["mean_win"] + p["mean_loss"]
    return p["mean_loss"] / total if total else float("nan")


def gain_at(p, precision, diverted_fraction):
    """Gain per query from diverting `diverted_fraction` of the queries at
    the given precision, using the average margins."""
    return diverted_fraction * (precision * p["mean_win"]
                                - (1 - precision) * p["mean_loss"])


# --------------------------------------------------------------------------
# The Gaussian part: maps predictive power to attainable gain.
# --------------------------------------------------------------------------

def auc_to_r(auc):
    """
    AUC -> Pearson correlation between score and gap, under bivariate
    normality. AUC fixes Somers' D = 2 AUC - 1, and for a bivariate normal
    D = (2/pi) arcsin(r).
    """
    return float(np.sin(np.clip(2 * auc - 1, -1, 1) * np.pi / 2))


def best_gain(mu, sigma, r, thresholds=None):
    """
    max over t of E[gap . 1(score > t)] for bivariate normal (gap, score).

    :return: (gain, threshold, diverted fraction at that threshold)
    """
    if thresholds is None:
        thresholds = np.linspace(-3.0, 4.0, 1401)
    g = mu * (1 - norm.cdf(thresholds)) + r * sigma * norm.pdf(thresholds)
    i = int(np.argmax(g))
    return float(g[i]), float(thresholds[i]), float(1 - norm.cdf(thresholds[i]))


def auc_for_gain(mu, sigma, target, hi_auc=0.999):
    """Smallest AUC whose attainable gain reaches `target`. None if even
    hi_auc cannot."""
    if best_gain(mu, sigma, auc_to_r(hi_auc))[0] < target:
        return None
    lo, hi = 0.5, hi_auc
    for _ in range(60):
        mid = (lo + hi) / 2
        if best_gain(mu, sigma, auc_to_r(mid))[0] < target:
            lo = mid
        else:
            hi = mid
    return hi


def reliability(split_half_r):
    """Spearman-Brown: split-half correlation -> reliability of the full
    measurement."""
    return 2 * split_half_r / (1 + split_half_r)


# --------------------------------------------------------------------------

def plot(p, be, rho, observed, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    sigma_true = p["sigma"] * np.sqrt(rho) if rho else None
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.4))

    # --- 1. the two populations ------------------------------------------
    gap = p["_gap"]
    # Data-driven range, symmetric around zero so the two populations are
    # visually comparable.
    lim = float(np.abs(gap).max()) * 1.05
    bins = np.linspace(-lim, lim, 61)
    ax[0].hist(gap[gap < 0], bins=bins, color="tab:orange", alpha=.85,
               label=f"vince e5 ({p['n_loss']}, media {p['mean_loss']:.3f})")
    ax[0].hist(gap[gap > 0], bins=bins, color="tab:blue", alpha=.85,
               label=f"vince bm25 ({p['n_win']}, media {p['mean_win']:.3f})")
    ax[0].axvline(0, c="grey", lw=1)
    ax[0].axvline(p["mu"], c="k", ls="--", lw=1.2,
                  label=f"gap medio {p['mu']:+.4f}")
    ax[0].set_xlabel("ndcg_bm25 - ndcg_semantic")
    ax[0].set_ylabel("query")
    ax[0].set_title(f"distribuzione del gap (skew {p['skew']:+.2f})", fontsize=11)
    ax[0].legend(fontsize=8)

    # --- 2. gain vs predictive power -------------------------------------
    aucs = np.linspace(0.50, 0.95, 200)
    ax[1].plot(aucs, [best_gain(p["mu"], p["sigma"], auc_to_r(a))[0] for a in aucs],
               color="tab:blue", label="sul gap osservato")
    if sigma_true:
        ax[1].plot(aucs, [best_gain(p["mu"], sigma_true, auc_to_r(a))[0] for a in aucs],
                   color="tab:red", label=f"sul gap vero (affidabilita {rho:.2f})")
        cap = float(np.sqrt(rho))
        cap_auc = (2 / np.pi * np.arcsin(cap) + 1) / 2
        ax[1].axvline(cap_auc, ls=":", c="tab:red", lw=1.2,
                      label=f"AUC max possibile {cap_auc:.2f}")
    ax[1].axhline(0, c="grey", lw=1)
    ax[1].axhline(p["oracle"], ls="--", c="grey", lw=1,
                  label=f"oracolo {p['oracle']:+.4f}")
    # Staggered offsets: the routers cluster tightly, so fixed ones overlap.
    # A router whose AUC has not been measured still has a precision, so it
    # appears on panel 3 but not on panel 2.
    for k, (_, row) in enumerate(observed.dropna(subset=["auc"]).iterrows()):
        ax[1].scatter(row["auc"], row["ndcg_gain"], zorder=5, s=45)
        ax[1].annotate(row["name"], (row["auc"], row["ndcg_gain"]),
                       textcoords="offset points",
                       xytext=(7, 6 if k % 2 == 0 else -12), fontsize=8)
    ax[1].set_xlabel("AUC del router")
    ax[1].set_ylabel("gain nDCG@10 per query")
    ax[1].set_title("guadagno ottenibile in funzione del potere predittivo", fontsize=11)
    ax[1].legend(fontsize=8)

    # --- 3. break-even ----------------------------------------------------
    prec = np.linspace(0.3, 0.9, 200)
    for frac, style in ((0.10, ":"), (0.25, "-"), (0.40, "--")):
        ax[2].plot(prec, [gain_at(p, x, frac) for x in prec], style,
                   color="tab:green", label=f"dirotta il {frac:.0%}")
    ax[2].axhline(0, c="grey", lw=1)
    ax[2].axvline(be, c="tab:red", lw=1.4, label=f"pareggio {be:.3f}")
    for k, (_, row) in enumerate(observed.iterrows()):
        ax[2].scatter(row["precision"], row["ndcg_gain"], zorder=5, s=45)
        ax[2].annotate(row["name"], (row["precision"], row["ndcg_gain"]),
                       textcoords="offset points",
                       xytext=(7, 6 if k % 2 == 0 else -12), fontsize=8)
    ax[2].set_xlabel("precisione sulle query dirottate")
    ax[2].set_ylabel("gain nDCG@10 per query")
    ax[2].set_title("un dirottamento sbagliato costa piu' di quanto\n"
                    "uno giusto renda", fontsize=11)
    ax[2].legend(fontsize=8)

    fig.tight_layout()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
    print(f"\nwrote {path}")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", default="./labeled_queries_test.parquet",
                        help="labelled queries with ndcg_bm25 / ndcg_semantic")
    parser.add_argument("--reliability", type=float, default=None,
                        help="SPLIT-HALF correlation of the per-query gap, from two "
                             "independent subsamples of the qrels. Spearman-Brown "
                             "turns it into the reliability of the full measurement. "
                             "Omit to skip the noise correction")
    parser.add_argument("--observed", default=None,
                        help="CSV with columns name,auc,precision,ndcg_gain, "
                             "transcribed from the evaluator output, to place the "
                             "trained routers on the two curves")
    parser.add_argument("--targets", type=float, nargs="+",
                        default=[0.01, 0.02, 0.03],
                        help="gains to report the required AUC for")
    parser.add_argument("--out-prefix", default="./results/routing_ceiling")
    parser.add_argument("--no-plot", action="store_true")
    args = parser.parse_args()

    df = pd.read_parquet(args.labels)
    missing = {"ndcg_bm25", "ndcg_semantic"} - set(df.columns)
    if missing:
        raise SystemExit(f"{args.labels} has no {sorted(missing)} column(s)")
    gap = df["ndcg_bm25"] - df["ndcg_semantic"]
    p = gap_profile(gap)
    p["_gap"] = gap
    be = break_even_precision(p)

    sp = system_profile(df)
    print("=" * 74)
    print(f"I DUE SISTEMI  ({args.labels}, n={p['n']})")
    print("=" * 74)
    print(f"  bm25      media {sp['mean_bm25']:.4f}  sd {sp['sd_bm25']:.4f}  "
          f"query a zero {sp['zero_bm25']}")
    print(f"  semantic  media {sp['mean_semantic']:.4f}  sd {sp['sd_semantic']:.4f}  "
          f"query a zero {sp['zero_semantic']}")
    print(f"\n  correlazione fra i due nDCG@10 per query:")
    print(f"     Pearson {sp['pearson']:+.3f}   Spearman {sp['spearman']:+.3f}   "
          f"Kendall {sp['kendall']:+.3f}")
    print(f"  sd del gap {sp['sd_gap']:.4f}, contro {sp['sd_if_independent']:.4f} "
          f"se i due sistemi fossero scorrelati "
          f"({1 - sp['sd_gap'] / sp['sd_if_independent']:.0%} in meno)")

    labels = label_distribution(df)
    if labels is not None:
        print(f"\n  distribuzione delle label (dopo il filtro epsilon):")
        for name, row in labels.iterrows():
            print(f"     {str(name):<10} {int(row['n']):5}  {row['share']:6.1%}")
    else:
        print("\n  nessuna colonna 'label' in questo parquet")

    print("\n" + "=" * 74)
    print(f"GAP PROFILE  ({args.labels}, n={p['n']})")
    print("=" * 74)
    print(f"  vince bm25 : {p['n_win']:4}  margine medio {p['mean_win']:.4f}  "
          f"mediano {p['median_win']:.4f}")
    print(f"  vince e5   : {p['n_loss']:4}  margine medio {p['mean_loss']:.4f}  "
          f"mediano {p['median_loss']:.4f}")
    print(f"  pari       : {p['n_tie']:4}")
    print(f"  gap medio {p['mu']:+.4f}   sd {p['sigma']:.4f}   skew {p['skew']:+.3f}")

    print(f"\n  ORACOLO (somma dei gap positivi / n)   {p['oracle']:+.4f}")
    print(f"  PRECISIONE DI PAREGGIO                {be:.4f}")
    print(f"     un dirottamento giusto rende {p['mean_win']:.4f}, "
          f"uno sbagliato costa {p['mean_loss']:.4f}")

    # Sanity check: if the Gaussian model cannot reproduce the measured
    # oracle, the AUC -> gain mapping built on it is not to be trusted.
    orc_model = p["mu"] * norm.cdf(p["mu"] / p["sigma"]) + p["sigma"] * norm.pdf(p["mu"] / p["sigma"])
    print(f"\n  controllo del modello gaussiano: oracolo previsto {orc_model:+.4f} "
          f"contro {p['oracle']:+.4f} misurato "
          f"({abs(orc_model - p['oracle']) / p['oracle']:.1%} di scarto)")

    rho = None
    sigma_eff = p["sigma"]
    if args.reliability is not None:
        rho = reliability(args.reliability)
        sigma_eff = p["sigma"] * np.sqrt(rho)
        orc_true = p["mu"] * norm.cdf(p["mu"] / sigma_eff) + sigma_eff * norm.pdf(p["mu"] / sigma_eff)
        cap = float(np.sqrt(rho))
        cap_auc = (2 / np.pi * np.arcsin(cap) + 1) / 2
        print("\n" + "=" * 74)
        print("CORREZIONE PER IL RUMORE DI MISURA")
        print("=" * 74)
        print(f"  split-half del gap {args.reliability:.3f} -> affidabilita {rho:.3f} "
              f"(Spearman-Brown)")
        print(f"  quindi il {1 - rho:.0%} della varianza del gap per query non e' "
              f"una proprieta della query")
        print(f"  ORACOLO SUL GAP VERO                  {orc_true:+.4f}   "
              f"({orc_true / p['oracle']:.0%} di quello nominale)")
        print(f"  correlazione massima col bersaglio osservato {cap:.3f}, "
              f"cioe AUC {cap_auc:.3f}")
        print(f"  gain di un modello perfetto del gap vero "
              f"{best_gain(p['mu'], sigma_eff, cap)[0]:+.4f}")

    print("\n" + "=" * 74)
    print("POTERE PREDITTIVO RICHIESTO" + ("  (sul gap vero)" if rho else ""))
    print("=" * 74)
    for target in args.targets:
        auc = auc_for_gain(p["mu"], sigma_eff, target)
        if auc is None:
            print(f"  gain {target:+.3f}: irraggiungibile a qualsiasi AUC")
        else:
            _, _, frac = best_gain(p["mu"], sigma_eff, auc_to_r(auc))
            print(f"  gain {target:+.3f}: AUC {auc:.3f}  "
                  f"(dirottando il {frac:.0%} delle query)")

    observed = pd.DataFrame(columns=["name", "auc", "precision", "ndcg_gain"])
    if args.observed:
        observed = pd.read_csv(args.observed)
        print("\n" + "=" * 74)
        print("ROUTER ADDESTRATI: misurato contro ottenibile")
        print("=" * 74)
        print(f"{'router':<18}{'AUC':>7}{'prec':>8}{'pareggio':>10}"
              f"{'gain':>9}{'ottenibile':>12}")
        for _, row in observed.iterrows():
            has_auc = pd.notna(row["auc"])
            att = (f"{best_gain(p['mu'], sigma_eff, auc_to_r(row['auc']))[0]:+.4f}"
                   if has_auc else "-")
            auc_s = f"{row['auc']:.3f}" if has_auc else "-"
            flag = "sopra" if row["precision"] > be else "sotto"
            print(f"{row['name']:<18}{auc_s:>7}{row['precision']:>8.3f}"
                  f"{flag:>10}{row['ndcg_gain']:>+9.4f}{att:>12}")

    curve = pd.DataFrame({"auc": np.linspace(0.50, 0.95, 91)})
    curve["gain_observed_gap"] = [best_gain(p["mu"], p["sigma"], auc_to_r(a))[0]
                                  for a in curve["auc"]]
    if rho:
        curve["gain_true_gap"] = [best_gain(p["mu"], sigma_eff, auc_to_r(a))[0]
                                  for a in curve["auc"]]
    Path(args.out_prefix).parent.mkdir(parents=True, exist_ok=True)
    curve.to_csv(f"{args.out_prefix}_curve.csv", index=False)
    print(f"\nwrote {args.out_prefix}_curve.csv")

    if not args.no_plot:
        plot(p, be, rho, observed, f"{args.out_prefix}.png")


if __name__ == "__main__":
    main()
