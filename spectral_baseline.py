"""Spectral baselines (forestloss/spectral.py): tune one threshold per method on validation, then
apply it once to test. CPU only.

The threshold is the one with the best pooled validation Dice of the loss class (same metric and
ignored pixels as the trained models). Writes, per method,
  artifacts/baselines/<split>/<method>/run.json                        threshold, validation / test Dice
  artifacts/baselines/<split>/<method>/tile_counts_<validation|testing>.csv   input to report.py
and adds the methods to selection.csv, so report.py compares them with the models.

  python spectral_baseline.py [--workers 8]
  python -m sweep.cluster --cpu --time 4:00:00 spectral_baseline.py     (as a cluster CPU job)
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

from tqdm import tqdm

from forestloss import protocol as P
from forestloss import baselines, paths, selection, spectral
from forestloss.data import get_samples


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0,
                   help="Only picks the tables directory: the baselines use no training data.")
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()

    per_split = {}
    for split in ("validation", "testing"):
        samples = get_samples(split, args.split, 1.0)
        with ProcessPoolExecutor(args.workers) as pool:
            out = list(tqdm(pool.map(partial(spectral.tile_histograms, min_cc_size=P.MIN_CC_SIZE), samples,
                                     chunksize=4), total=len(samples), desc=split))
        per_split[split] = {s["sample_id"]: o for s, o in zip(samples, out)}

    rows = []
    for name, (display, _, _) in spectral.METHODS.items():
        tiles = {split: {t: h[name] for t, h in per_split[split].items()} for split in per_split}
        k, _ = baselines.best_threshold(tiles["validation"])
        out_dir = baselines.run_dir(args.split, name)
        record = {"model": name, "display_name": display, "split_scheme": args.split}
        val = baselines.write_run(out_dir, tiles, k, spectral.EDGES, record)
        print(f"{display:18s} threshold {spectral.EDGES[k]:+.3f}: validation Dice {val:.4f}")
        rows.append(baselines.selection_row(name, display, [out_dir], [val]))

    out = paths.tables_dir(args.split, args.data_percentage)
    os.makedirs(out, exist_ok=True)
    selection.update_table(os.path.join(out, "selection.csv"), rows)


if __name__ == "__main__":
    main()
