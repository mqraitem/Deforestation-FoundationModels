"""Two-stage selection on validation (forestloss/selection.py): print every model's grid, finalists and
selected setting, and write
  artifacts/tables/<split>/datapct-<p>/grid.csv        every (model, lr, epochs): seed-0 and multi-seed Dice
  artifacts/tables/<split>/datapct-<p>/selection.csv   the selected setting per model (input to evaluate.py)

  python select_runs.py [--models utae unet3d] [--data_percentage 1.0]
Needs no GPU: it reads the final validation Dice each training run recorded.
"""
import argparse
import os
import statistics

import pandas as pd

from forestloss import protocol as P
from forestloss import paths, selection
from forestloss.models import MODELS


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=list(MODELS))
    args = p.parse_args()

    table = selection.collect(args.split, args.data_percentage)
    grid, selected = [], []
    for model in [m for m in MODELS if m in table and (not args.models or m in args.models)]:
        configs = table[model]
        choice, rows = selection.select(configs)
        fin = selection.finalists(configs)
        print(f"\n== {MODELS[model]['display']} ({model})"
              + ("" if selection.stage1_complete(configs) else "   [stage 1 incomplete]"))
        print(f"   {'lr':>7} {'epochs':>6} {'seed 0':>7}   {'seeds':<7} {'mean':>7} {'sd':>7}")
        for cfg in sorted(configs, key=lambda c: -configs[c].get(0, (-1,))[0]):
            seeds = configs[cfg]
            vals = [seeds[s][0] for s in sorted(seeds)]
            mark = "*" if cfg == choice else ("f" if cfg in fin else " ")
            s0 = f"{seeds[0][0]:.4f}" if 0 in seeds else "-"
            sd = statistics.stdev(vals) if len(vals) > 1 else float("nan")
            print(f" {mark} {cfg[0]:>7g} {cfg[1]:>6} {s0:>7}   {' '.join(map(str, sorted(seeds))):<7} "
                  f"{statistics.fmean(vals):.4f} {sd:.4f}")
            grid.append({"model": model, "lr": cfg[0], "epochs": cfg[1], "seed0": seeds[0][0] if 0 in seeds else None,
                         "seeds": " ".join(map(str, sorted(seeds))), "mean": statistics.fmean(vals), "sd": sd,
                         "finalist": cfg in fin, "selected": cfg == choice})
        if choice is None:
            if not selection.stage1_complete(configs):
                print("   no selection yet: stage 1 incomplete")
            else:
                pending = [f"lr {r['lr']:g} @ {r['epochs']} (seeds {r['seeds']})" for r in rows if not r["complete"]]
                print(f"   no selection yet: stage 2 incomplete for {', '.join(pending)}")
            continue
        best = next(r for r in rows if (r["lr"], r["epochs"]) == choice)
        print(f"   selected: lr {choice[0]:g} @ {choice[1]} epochs, validation Dice {best['mean']:.4f} ± {best['sd']:.4f}"
              "   (* selected, f finalist)")
        selected.append({"model": model, "display_name": MODELS[model]["display"], "lr": choice[0],
                         "epochs": choice[1], "val_mean": best["mean"], "val_sd": best["sd"],
                         "val_seed_values": " ".join(f"{v:.6f}" for v in best["values"]),
                         "run_dirs": " ".join(os.path.relpath(d, paths.REPO_ROOT) for d in best["run_dirs"])})

    out = paths.tables_dir(args.split, args.data_percentage)
    os.makedirs(out, exist_ok=True)
    for name, rows in (("grid.csv", grid), ("selection.csv", selected)):
        if rows:
            path = os.path.join(out, name)
            new = pd.DataFrame(rows)
            if os.path.exists(path):  # keep the rows of models not in this call
                old = pd.read_csv(path, float_precision="round_trip")
                new = pd.concat([old[~old.model.isin(new.model)], new])
                new = new.sort_values("model", key=lambda m: m.map(list(MODELS).index), kind="stable")
            new.to_csv(path, index=False)
            print(f"wrote {path}")


if __name__ == "__main__":
    main()
