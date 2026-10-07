import pandas as pd
from scipy import stats

DATASETS = ("dl19", "dl20", "dlhard")
MEASURES = ("nDCG@10", "R(rel=2)@1000", "RR(rel=2)@10")
PAIRS = [("rrf_full", "rrf_pruned30"), ("wrrf_full", "wrrf_pruned30"),
         ("bm25_full", "bm25_pruned30"), ("dense_full", "dense_pruned30")]


def load(name, tags=("full", "pruned30"), out_dir="results"):
    return pd.concat([pd.read_csv(f"{out_dir}/{name}_{t}_perquery.csv") for t in tags])

def paired(name, sys_a, sys_b, measure):
    df = load(name)
    wide = df[df["measure"] == measure].pivot(index="qid", columns="name", values="value")
    return wide[sys_a], wide[sys_b]

def summary(name):
    return load(name).groupby(["name", "measure"])["value"].mean().unstack().round(4)


def compare(full, pruned, alpha=0.05):#, margin_frac=0.05):
    """Sceglie il test in base alla normalita' delle differenze (Shapiro-Wilk)."""
    diff = pruned - full
    #margin = margin_frac * full.mean()
    if (diff == 0).all():                       # sistemi identici su ogni query
        return "none", 1.0, 1.0#, 1.0
    p_normal = stats.shapiro(diff).pvalue
    if p_normal >= alpha:                       # differenze compatibili con una gaussiana
        test = "ttest"
        p_diff = stats.ttest_rel(full, pruned).pvalue
        #p_equiv = stats.ttest_1samp(diff, -margin, alternative="greater").pvalue
    else:
        test = "wilcoxon"
        p_diff = stats.wilcoxon(full, pruned).pvalue
        #p_equiv = stats.wilcoxon(diff + margin, alternative="greater").pvalue
    return test, p_normal, p_diff#, p_equiv


def main(out_dir="results"):
    rows = []
    for name in DATASETS:
        summary(name).to_csv(f"{out_dir}/{name}_summary.csv")
        for sys_a, sys_b in PAIRS:
            for measure in MEASURES:
                full, pruned = paired(name, sys_a, sys_b, measure)
                #test, p_normal, p_diff, p_equiv = compare(full, pruned)
                test, p_normal, p_diff = compare(full, pruned)
                rows.append({"dataset": name, "measure": measure, "full": sys_a, "pruned": sys_b,
                             "mean_full": full.mean(), "mean_pruned": pruned.mean(),
                             "mean_diff": (pruned - full).mean(),
                             "test": test, "p_normal": p_normal,
                             "p_diff": p_diff})#, "p_equiv": p_equiv})
    tests = pd.DataFrame(rows).round(4)
    tests.to_csv(f"{out_dir}/tests.csv", index=False)
    print(tests.to_string())


if __name__ == "__main__":
    main()