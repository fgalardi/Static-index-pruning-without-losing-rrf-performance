import pandas as pd
from scipy import stats

DATASETS = ("dl19", "dl20", "dlhard")
MEASURES = ("nDCG@10", "R(rel=2)@1000", "RR(rel=2)@10")
PAIRS = [("rrf_full", "rrf_pruned30"), ("wrrf_full", "wrrf_pruned30")]


def load(name, tags=("full", "pruned30"), out_dir="results"):
    return pd.concat([pd.read_csv(f"{out_dir}/{name}_{t}_perquery.csv") for t in tags])

def paired(name, sys_a, sys_b, measure):
    df = load(name)
    wide = df[df["measure"] == measure].pivot(index="qid", columns="name", values="value")
    return wide[sys_a], wide[sys_b]

def summary(name):
    return load(name).groupby(["name", "measure"])["value"].mean().unstack().round(4)


def main(out_dir="results"):
    rows = []
    for name in DATASETS:
        summary(name).to_csv(f"{out_dir}/{name}_summary.csv")
        for sys_a, sys_b in PAIRS:
            for measure in MEASURES:
                full, pruned = paired(name, sys_a, sys_b, measure)
                _, p_diff = stats.ttest_rel(full, pruned)
                margin = 0.05 * full.mean()
                _, p_eq = stats.ttest_1samp(pruned - full, -margin, alternative="greater")
                rows.append({"dataset": name, "measure": measure, "full": sys_a, "pruned": sys_b,
                             "mean_full": full.mean(), "mean_pruned": pruned.mean(),
                             "p_diff": p_diff, "p_equiv": p_eq})
    tests = pd.DataFrame(rows).round(4)
    tests.to_csv(f"{out_dir}/tests.csv", index=False)
    print(tests)


if __name__ == "__main__":
    main()