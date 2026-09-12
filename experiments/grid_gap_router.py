"""
Grid search over the gap router's training hyper-parameters.

Reports the DISTRIBUTION, not the winner.

The reason is measured, not stylistic. Retraining one configuration with a
different seed moved this router's dev figure by 0.0075 -- more than any
effect measured anywhere in this project. With a per-measurement standard
error around 0.004, the maximum over N configurations sits about
SE*sqrt(2 ln N) above the mean: roughly +0.008 on 18 configurations,
entirely from noise. Reporting that maximum would show an improvement twice
the size of the best real one, and it would evaporate on the test set --
which is exactly what happened twice already, with the threshold sweep
(dev +0.0129, test -0.0001) and with the Huber delta.

So the output here is min / max / mean / sd across the grid, and each
configuration is averaged over its seeds before anything is compared. If
every configuration lands inside the same band, that is the result: no
choice of hyper-parameters produces an effect, and the spread between
configurations is the same size as the spread between seeds of one.

Selection INSIDE a run follows --select-on, applied to the history the
training script writes, so it matches what that run actually kept.

    python -m experiments.grid_gap_router --seeds 1 2
    python -m experiments.grid_gap_router --dry-run        # just list the runs
"""
import argparse
import itertools
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from routing.heads import SELECT_ON, SMOOTH_WINDOW

GRID = {
    "batch_size": [8, 16, 32],
    "encoder_lr": [1e-5, 2e-5, 5e-5],
    "epochs": [4, 8],
}
SCRATCH = Path("./artifacts/finetuned/_grid")


def selected_row(history, select_on):
    """
    The validation the run kept, recomputed from its history with the same
    rule the training script used -- so the numbers reported here describe
    the checkpoint that was actually saved.
    """
    h = pd.read_csv(history)
    if select_on == "loss":
        return h.loc[h.val_huber.idxmin()]
    # Both maximised criteria are smoothed exactly as the training script
    # smooths them, so the row reported here is the checkpoint it kept.
    smoothed = h[select_on].rolling(SMOOTH_WINDOW, min_periods=1).mean()
    return h.loc[smoothed.idxmax()]


def eval_every_for(cfg, args):
    """
    How often to validate, so that EVERY configuration gets the same number
    of validations.

    The kept checkpoint is the best of those validations, and the maximum
    over N noisy measurements sits about SE*sqrt(2 ln N) above the mean. With
    a fixed --eval-every the long configurations get far more validations
    than the short ones -- 51 against 6 here -- so they collect a larger
    inflation for free, and part of the apparent spread between configurations
    is that artefact rather than any effect of the hyper-parameters.

    Holding the count fixed does not remove the inflation; it makes it the
    same constant everywhere, which is what the comparison needs. The absolute
    dev figure is still optimistic, and is still not the number to report:
    that one comes from a single evaluation on the test set.
    """
    if args.eval_every:                     # explicit value wins, verbatim
        return args.eval_every
    # drop_last=True in the training loader, hence the floor division.
    steps = (args.n_train // cfg["batch_size"]) * cfg["epochs"]
    return max(1, steps // args.validations)


def run_one(cfg, seed, args):
    """One training run. Returns its selected-validation row, or None if the
    run failed -- one broken configuration should not lose the others."""
    tag = (f"b{cfg['batch_size']}_lr{cfg['encoder_lr']:g}_e{cfg['epochs']}_s{seed}"
           + (f"_{args.select_on}" if args.select_on != "ndcg" else "")
           + ("_reinit" if args.reinit_top_layers else ""))
    out = SCRATCH / f"{tag}.pt"
    cmd = [sys.executable, "-m", "routing.neural_routing_reg",
           "--train", args.train, "--dev", args.dev,
           "--trainable-layers", str(args.trainable_layers),
           "--eval-every", str(eval_every_for(cfg, args)),
           "--batch-size", str(cfg["batch_size"]),
           "--encoder-lr", str(cfg["encoder_lr"]),
           "--epochs", str(cfg["epochs"]),
           "--select-on", args.select_on,
           "--seed", str(seed), "--out", str(out), "--no-plot"]
    if args.reinit_top_layers:
        cmd.append("--reinit-top-layers")
    print(f"\n=== {tag} ===", flush=True)
    if args.dry_run:
        print("  " + " ".join(cmd))
        return None
    proc = subprocess.run(cmd, capture_output=not args.verbose, text=True)
    if proc.returncode != 0:
        print(f"  !! failed (exit {proc.returncode})")
        if proc.stderr:
            print("  " + proc.stderr.strip().splitlines()[-1])
        return None

    row = selected_row(out.with_name(out.stem + "_history.csv"), args.select_on)
    # The checkpoints are ~250 MB each; keeping all of them would cost
    # several GB for models that exist only to produce one row.
    if not args.keep_checkpoints:
        out.unlink(missing_ok=True)
    return {**cfg, "seed": seed, "step": int(row.step), "ndcg": float(row.ndcg),
            "best_ndcg": float(row.best_ndcg), "spearman": float(row.spearman),
            "routed": int(row.routed), "precision_bm25": float(row.precision_bm25),
            "f1": float(row.f1), "val_huber": float(row.val_huber)}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--train", default="./labeled_queries.parquet")
    parser.add_argument("--dev", default="./labeled_queries_dev.parquet")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1, 2])
    parser.add_argument("--select-on", default="ndcg", choices=SELECT_ON)
    parser.add_argument("--trainable-layers", type=int, default=2)
    # Passed through to every run rather than added as a grid dimension: the
    # two variants are different models, and mixing them into one
    # distribution would hide both. Run the grid twice and compare the two
    # summaries -- that comparison is the control.
    parser.add_argument("--reinit-top-layers", action="store_true",
                        help="discard the pretrained weights of the trainable "
                             "encoder blocks in every run. If the distribution "
                             "does not move, the pretrained representation was "
                             "not contributing")
    parser.add_argument("--validations", type=int, default=20,
                        help="validations per run, held constant across "
                             "configurations so the selection inflation is the "
                             "same for all of them; --eval-every is derived "
                             "from it")
    parser.add_argument("--eval-every", type=int, default=None,
                        help="fixed interval instead, used verbatim. Leaves the "
                             "long configurations with more validations than "
                             "the short ones, and therefore a higher maximum "
                             "for free")
    parser.add_argument("--out", default=None,
                        help="default: results/grid_gap_router[_reinit].csv")
    parser.add_argument("--keep-checkpoints", action="store_true")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the commands without running them")
    parser.add_argument("--verbose", action="store_true",
                        help="let each run print to the terminal")
    args = parser.parse_args()
    if args.out is None:
        # The selection criterion and the re-init flag are part of the name:
        # without them a grid run on --select-on f1 would silently overwrite
        # the nDCG-selected one, and the two are not comparable rows of the
        # same table. "ndcg" adds no suffix so the file already on disk keeps
        # its name.
        args.out = ("./results/grid_gap_router"
                    + (f"_{args.select_on}" if args.select_on != "ndcg" else "")
                    + ("_reinit" if args.reinit_top_layers else "") + ".csv")

    args.n_train = len(pd.read_parquet(args.train))

    SCRATCH.mkdir(parents=True, exist_ok=True)
    if args.reinit_top_layers:
        print("CONTROLLO: pesi pre-addestrati scartati sui blocchi addestrabili")
    configs = [dict(zip(GRID, v)) for v in itertools.product(*GRID.values())]
    print(f"{len(configs)} configurations x {len(args.seeds)} seeds "
          f"= {len(configs) * len(args.seeds)} runs on {args.n_train} queries")
    if args.eval_every:
        print(f"  --eval-every {args.eval_every} fisso: le configurazioni lunghe "
              f"faranno piu' validazioni delle corte")
    else:
        ev = sorted({(c["batch_size"], c["epochs"], eval_every_for(c, args))
                     for c in configs})
        print(f"  {args.validations} validazioni per run; eval-every da "
              f"{min(e for *_, e in ev)} a {max(e for *_, e in ev)} a seconda "
              f"della configurazione")

    rows = [r for cfg in configs for seed in args.seeds
            if (r := run_one(cfg, seed, args)) is not None]
    if not rows:
        print("no run completed")
        return

    df = pd.DataFrame(rows)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    keys = list(GRID)
    # There are TWO nested selections and --select-on drives BOTH: which
    # checkpoint a run keeps (done by the training script, recomputed in
    # selected_row) and which configuration comes out on top here. Ranking
    # the configurations by nDCG while the checkpoints were kept on F1 would
    # mix the two criteria, and an arm meant to show what optimising F1 costs
    # would be partly rescued by an nDCG-based ranking. Both metrics are
    # always reported, so the comparison across arms stays readable.
    rank_on = "val_huber" if args.select_on == "loss" else args.select_on
    # Averaged over seeds BEFORE anything is compared: otherwise the best
    # configuration is partly just the one with the luckiest seed.
    per_cfg = (df.groupby(keys)
                 .agg(ndcg_mean=("ndcg", "mean"), ndcg_sd=("ndcg", "std"),
                      f1_mean=("f1", "mean"), f1_sd=("f1", "std"),
                      huber_mean=("val_huber", "mean"),
                      spearman_mean=("spearman", "mean"),
                      routed_mean=("routed", "mean"), n=("ndcg", "size"))
                 .reset_index())
    rank_col = {"val_huber": "huber_mean"}.get(rank_on, f"{rank_on}_mean")
    per_cfg = per_cfg.sort_values(rank_col, ascending=(rank_on == "val_huber"))

    # encoder_lr printed in scientific notation: at four decimals 1e-5 and
    # 2e-5 both render as 0.0000 and the rows look duplicated.
    show = per_cfg.copy()
    show["encoder_lr"] = show["encoder_lr"].map(lambda v: f"{v:.0e}")
    print("\n" + "=" * 78)
    print(f"PER CONFIGURATION (mean over {len(args.seeds)} seeds), "
          f"best first by {rank_col}")
    print("=" * 78)
    print(show.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n" + "=" * 78)
    print("DISTRIBUTION -- this is the result, not the top row")
    print("=" * 78)
    print(f"  configurazioni        {len(per_cfg)}")
    print(f"  criterio di selezione {args.select_on}  (checkpoint e classifica)")
    # The selection metric first -- it is the one the arm optimised -- and the
    # nDCG next to it whatever the criterion, since that is the metric of
    # record and the only one comparable across arms.
    for label, col, raw in (("selezione", rank_col, rank_on),
                            ("nDCG@10  ", "ndcg_mean", "ndcg")):
        if col == "ndcg_mean" and rank_col == "ndcg_mean" and label == "nDCG@10  ":
            continue
        v = per_cfg[col]
        within = df.groupby(keys)[raw].std().mean()
        name = f"{label} ({raw})" if label == "selezione" else label
        print(f"  {name:<22s} da {v.min():.4f} a {v.max():.4f}   "
              f"media {v.mean():.4f}   sd fra config {v.std():.4f}   "
              f"sd fra semi {within:.4f}")
    spread_cfg = per_cfg.ndcg_mean

    # Without the always-semantic baseline the numbers above are not a
    # result: a router's nDCG only means something next to what not routing
    # at all would have scored on the same queries.
    dev = pd.read_parquet(args.dev)
    baseline = float(dev["ndcg_semantic"].mean())
    beat = int((spread_cfg > baseline).sum())
    print(f"\n  solo denso (always-semantic)  {baseline:.4f}")
    print(f"  configurazioni che lo battono  {beat} su {len(per_cfg)}")
    if beat:
        print(f"  margine della migliore         {spread_cfg.max() - baseline:+.4f}")
    print("\n  Se le due deviazioni sono simili, la scelta degli iperparametri "
          "non\n  produce un effetto distinguibile dal rumore di riaddestramento.")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
