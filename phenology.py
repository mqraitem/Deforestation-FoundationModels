"""Do models mistake seasonal browning for forest loss? (CPU; follows analysis.py)

Browning = NDVI drop from the before date to the after date (NDVI_before - NDVI_after; positive = less
green), on pixels clear (Fmask bits 0-4, nodata) on both dates. Measured on labelled no-loss pixels
farther than 2 px from any loss pixel ("background"), so clearing edges do not count; on loss pixels it
is the clearing's own signal. No forest mask: background includes pasture and savanna, which also brown.

From the saved score maps (save_maps.py) at each run's validation-tuned cutoff (cutoff.json):
  artifacts/analysis/phenology_pixels.csv  per run, split, biome x season and browning bin: background
                                           pixels and false alarms among them; loss pixels and hits
  artifacts/analysis/phenology_tiles.csv   per run and tile: background browning (median, share > 0.1),
                                           false alarms / clear background pixels, hits / clear loss pixels
Prints, per stratum, the false-alarm rate by browning bin and the tile-level Spearman correlation of
browning with false-alarm rate and with recall (computed per seed, then averaged).

  python -m sweep.cluster --cpu --cpus 8 --time 2:00:00 phenology.py
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation
from scipy.stats import spearmanr
from tqdm import tqdm

from forestloss import paths
from forestloss import protocol as P
from forestloss.data import get_samples, load_label
from forestloss.selection import ORDER
from forestloss.spectral import RED, read_hls, _index

SPLITS = ("validation", "testing")
BIN_EDGES = np.array([-np.inf, 0.0, 0.05, 0.1, 0.2, 0.3, np.inf])
BIN_NAMES = ["<0", "0-0.05", "0.05-0.1", "0.1-0.2", "0.2-0.3", ">0.3"]
_EIGHT = np.ones((3, 3), bool)


def tile_features(sample):
    """(tile, browning-bin map int8 (-1 = not clear), category map int8 (0 other, 1 background, 2 loss),
    tile browning summary)."""
    before, after = read_hls(sample["hls_paths"][0]), read_hls(sample["hls_paths"][-1])
    d = _index(before, RED) - _index(after, RED)  # NaN unless clear on both dates
    gt = load_label(sample["label_path"], P.MIN_CC_SIZE)
    near = binary_dilation(gt == 1, structure=_EIGHT, iterations=2)
    cat = np.zeros(gt.shape, np.int8)
    cat[(gt == 0) & ~near] = 1
    cat[gt == 1] = 2
    clear = ~np.isnan(d)
    b = np.full(gt.shape, -1, np.int8)
    b[clear] = np.searchsorted(BIN_EDGES, d[clear], side="right") - 1
    bg = d[(cat == 1) & clear]
    loss = d[(cat == 2) & clear]
    summary = {"sample_id": sample["sample_id"], "bg_clear_px": int(bg.size),
               "browning_median": float(np.median(bg)) if bg.size else np.nan,
               "browning_share_gt_0.1": float((bg > 0.1).mean()) if bg.size else np.nan,
               "loss_dndvi_median": float(np.median(loss)) if loss.size else np.nan}
    return sample["sample_id"], b, cat, summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    p.add_argument("--workers", type=int, default=int(os.environ.get("NSLOTS", os.cpu_count() or 1)))
    args = p.parse_args()

    sel = pd.read_csv(os.path.join(paths.tables_dir(args.split, 1.0), "selection.csv"))
    sel = sel[sel.model.isin(args.models or ORDER)].sort_values("model", key=lambda m: m.map(ORDER.index))
    attrs = pd.read_csv(os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_attributes.csv")).set_index("sample_id")
    eco = pd.read_csv(os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_ecoregions.csv")).set_index("sample_id")
    attrs["biome"] = (eco.biome_name.reindex(attrs.index).str.replace("Tropical & Subtropical ", "")
                      .str.replace(" Broadleaf Forests", " forest").fillna("unknown"))
    attrs["stratum"] = attrs.biome + " / " + attrs.season + " season"

    pix_rows, tile_rows, summaries = [], [], []
    nb = len(BIN_NAMES)
    for split in SPLITS:
        samples = get_samples(split, args.split, 1.0)
        with ProcessPoolExecutor(args.workers) as ex:
            feats = {t: (b, c, s) for t, b, c, s in
                     tqdm(ex.map(tile_features, samples, chunksize=4), total=len(samples), desc=f"browning {split}")}
        summaries += [dict(s, split=split) for _, _, s in feats.values()]
        for row in sel.itertuples():
            if row.model in ("dnbr", "dndvi", "dnbr_multi", "dndvi_multi"):
                continue  # index-drop baselines are browning detectors by construction
            for run_dir in row.run_dirs.split():
                full = os.path.join(paths.REPO_ROOT, run_dir)
                maps, cut = os.path.join(full, f"score_maps_{split}.npz"), os.path.join(full, "cutoff.json")
                if not (os.path.exists(maps) and os.path.exists(cut)):
                    print(f"skipping {run_dir} ({split}): score maps or cutoff.json missing")
                    continue
                t = json.load(open(cut))["threshold"]
                z = np.load(maps)
                acc = {}  # stratum -> (4, nb): bg px, bg false alarms, loss px, loss hits
                for tile, score in zip(z["tiles"], z["scores"]):
                    b, cat, _ = feats[tile]
                    pred = np.nan_to_num(score.astype(np.float32), nan=-np.inf) >= t
                    ok = b >= 0
                    a = acc.setdefault(attrs.at[tile, "stratum"], np.zeros((4, nb), np.int64))
                    for k, (c, extra) in enumerate(((1, None), (1, pred), (2, None), (2, pred))):
                        m = ok & (cat == c) if extra is None else ok & (cat == c) & extra
                        a[k] += np.bincount(b[m], minlength=nb)
                    bg, loss = ok & (cat == 1), ok & (cat == 2)  # clear pixels, as the browning measure
                    tile_rows.append({"split": split, "model": row.display_name, "run": run_dir, "sample_id": tile,
                                      "bg_px": int(bg.sum()), "false_alarms": int((pred & bg).sum()),
                                      "loss_px": int(loss.sum()), "hits": int((pred & loss).sum())})
                for stratum, a in acc.items():
                    for i, name in enumerate(BIN_NAMES):
                        pix_rows.append({"split": split, "model": row.display_name, "run": run_dir,
                                         "stratum": stratum, "browning_bin": name, "bg_px": a[0, i],
                                         "bg_false_alarms": a[1, i], "loss_px": a[2, i], "loss_hits": a[3, i]})

    out = os.path.join(paths.ARTIFACTS_DIR, "analysis")
    px = pd.DataFrame(pix_rows)
    tl = pd.DataFrame(tile_rows).merge(pd.DataFrame(summaries), on=["split", "sample_id"])
    tl = tl.merge(attrs[["stratum", "biome", "season", "region"]], left_on="sample_id", right_index=True)
    px.to_csv(os.path.join(out, "phenology_pixels.csv"), index=False)
    tl.to_csv(os.path.join(out, "phenology_tiles.csv"), index=False)

    pd.set_option("display.width", 220)
    for split in SPLITS:
        x = px[px.split == split]
        main_strata = x[x.run == x.run.iloc[0]].groupby("stratum").loss_px.sum().loc[lambda s: s > 50000].index
        for stratum in main_strata:
            y = x[x.stratum == stratum]
            g = y.groupby(["model", "run", "browning_bin"], sort=False)[["bg_px", "bg_false_alarms", "loss_px", "loss_hits"]].sum()
            g["fa_per_1000"] = 1000 * g.bg_false_alarms / g.bg_px.clip(lower=1)
            g["recall"] = g.loss_hits / g.loss_px.clip(lower=1)
            m = g.groupby(["model", "browning_bin"], sort=False).mean()
            first = y.run.iloc[0]
            share = y[y.run == first].set_index("browning_bin")
            print(f"\n== {split}: {stratum}")
            print("share of background / loss pixels per browning bin:")
            print(pd.DataFrame({"background": share.bg_px / share.bg_px.sum(),
                                "loss": share.loss_px / max(share.loss_px.sum(), 1)}).T.round(3).to_string())
            print("false alarms per 1000 background pixels:")
            print(m.fa_per_1000.unstack()[BIN_NAMES].round(1).to_string())
        t = tl[(tl.split == split) & (tl.bg_clear_px >= 1000)].copy()
        t["fa_rate"], t["recall"] = t.false_alarms / t.bg_px.clip(lower=1), t.hits / t.loss_px.clip(lower=1)
        rows = []
        groups = list(t.groupby(["model", "biome", "run"], sort=False)) + \
            [((m, "all", r), g) for (m, r), g in t.groupby(["model", "run"], sort=False)]
        for (model, biome, run), g in groups:  # per run (seed), then the mean over seeds
            if len(g) < 20:
                continue
            gl = g[g.loss_px >= 50]
            rows.append({"model": model, "biome": biome, "run": run, "tiles": len(g),
                         "rho(browning, false-alarm rate)": spearmanr(g.browning_median, g.fa_rate).statistic,
                         "rho(browning, recall)": spearmanr(gl.browning_median, gl.recall).statistic if len(gl) >= 20 else np.nan})
        rows = pd.DataFrame(rows).groupby(["model", "biome"], sort=False).mean(numeric_only=True).reset_index()
        print(f"\n== {split}: tile-level Spearman correlation with background browning, per seed then "
              f"averaged (tiles with >= 1000 clear background px; recall on tiles with >= 50 clear loss px)")
        print(rows.pivot(index="model", columns="biome").round(2).to_string())
    print(f"\nwrote {os.path.relpath(out, paths.REPO_ROOT)}/phenology_{{pixels,tiles}}.csv")


if __name__ == "__main__":
    main()
