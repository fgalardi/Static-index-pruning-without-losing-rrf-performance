"""Controllo di coerenza (sola lettura):
1) grafici (all_tests.csv di grid_tost) vs tabelle di grid_tost: valori e '≈'
2) valori di grid_tost vs tabelle di grid (senza TOST)."""
import re
from pathlib import Path
import pandas as pd

TOST, GRID = Path("results/grid_tost"), Path("results/grid")
DATASETS, FUSIONS, FAMILIES = ("dl19", "dl20", "dlhard"), ("rrf", "wrrf"), ("qt5qt5", "qt5qds")
TOL = 5e-5                                   # le tabelle sono arrotondate a 4 decimali


def num(cell):
    m = re.search(r"-?\d+\.\d+", str(cell))
    return float(m.group()) if m else None


def main():
    long = pd.read_csv(TOST / "all_tests.csv")
    err_tost, err_grid, n = 0, 0, 0
    for ds in DATASETS:
        for fu in FUSIONS:
            for fam in FAMILIES:
                t_tost = pd.read_csv(TOST / f"{ds}_{fu}_{fam}.csv", index_col=0)
                f_grid = GRID / f"{ds}_{fu}_{fam}.csv"
                t_grid = pd.read_csv(f_grid, index_col=0) if f_grid.exists() else None
                sub = long[(long.dataset == ds) & (long.fusion == fu) & (long.family == fam)]
                for r in sub.itertuples():
                    n += 1
                    cell = t_tost.loc[r.config, r.measure]
                    # 1) grafico vs tabella grid_tost
                    if abs(num(cell) - r.mean) > TOL or ("≈" in str(cell)) != (r.p_equiv < 0.05):
                        err_tost += 1
                        print(f"[tost] {ds} {fu} {fam} {r.config} {r.measure}: "
                              f"tabella={cell} csv={r.mean:.4f} p={r.p_equiv:.3f}")
                    # 2) valori grid_tost vs grid
                    if t_grid is not None:
                        g = num(t_grid.loc[r.config, r.measure])
                        if g is None or abs(g - r.mean) > TOL:
                            err_grid += 1
                            print(f"[grid] {ds} {fu} {fam} {r.config} {r.measure}: "
                                  f"grid={t_grid.loc[r.config, r.measure]} tost={r.mean:.4f}")
                # anche la riga 'full' (linea tratteggiata)
                if t_grid is not None:
                    for m in sub.measure.unique():
                        a, b = num(t_tost.loc["full", m]), num(t_grid.loc["full", m])
                        if abs(a - b) > TOL:
                            err_grid += 1
                            print(f"[grid full] {ds} {fu} {fam} {m}: grid={b} tost={a}")
    print(f"\n{n} celle controllate | differenze grafici vs grid_tost: {err_tost} "
          f"| differenze grid_tost vs grid: {err_grid}")


if __name__ == "__main__":
    main()