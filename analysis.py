"""Where models win and fail (docs/next_steps_2026-12-06.md, section 3), from the saved score maps
(save_maps.py) at each run's validation-tuned cutoff (cutoff.json, pr_curves.py). CPU.

Per model (mean over seeds) and split, written to artifacts/tables/<split>/datapct-<p>/:
  analysis_strata.csv   pooled Dice at the tuned cutoff and AP within strata of tiles:
                          biome (RESOLVE 2017, ecoregions.py), region, cloud (mean Fmask
                          contamination over the 4 dates: <10 / 10-30 / 30-50 / >50%), season of the
                          after date (tile_attributes.py), and whether the 4 dates cross New Year
  analysis_errors.csv   recall of high-confidence (alert_conf 4) vs lower-confidence (2-3) loss pixels;
                          false positives within 2 px of a loss pixel (boundary) vs farther (false
                          alarms); missed loss pixels in events the prediction touches (boundary /
                          partial) vs in events it misses entirely
  analysis_area.csv     loss area per tile (ha; 30 m pixels = 0.09 ha) predicted vs reference: total
                          ratio, regression slope / R^2 over tiles, at the tuned cutoff and the default one

  python analysis.py [--models prithvi_300m_prinorm utae lightgbm]
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import rasterio
from scipy.ndimage import binary_dilation
from scipy.ndimage import label as cc_label
from tqdm import tqdm

from forestloss import paths, pixels, runs, spectral
from forestloss import protocol as P
from forestloss.baselines import histogram
from forestloss.data import _pad, get_samples, load_label
from forestloss.models import MODELS
from forestloss.selection import ORDER
from pr_curves import average_precision, curve

SPLITS = ("validation", "testing")
LOGIT_EDGES = np.round(np.arange(-20.0, 20.0 + 1e-9, 0.01), 2)
CLOUD_BINS = (0, 0.1, 0.3, 0.5, 1.01)
CLOUD_NAMES = ("<10%", "10-30%", "30-50%", ">50%")
HA_PER_PX = 0.09
STRATA = ("biome", "region", "cloud", "season", "year_crossing")
_EIGHT = np.ones((3, 3), bool)


def edges_for(model):
    return LOGIT_EDGES if model in MODELS else (spectral.EDGES if model in spectral.METHODS else pixels.EDGES)


def labels(samples):
    """{tile: (gt (-1/0/1), alert confidence)}"""
    out = {}
    for s in tqdm(samples, desc="labels"):
        with rasterio.open(s["label_path"]) as src:
            conf = _pad(src.read(2), 0)
        out[s["sample_id"]] = (load_label(s["label_path"], P.MIN_CC_SIZE), conf)
    return out


def tile_stats(score, gt, conf, t, t_default, edges):
    """Histogram of the scores and the error breakdown of one tile at threshold t."""
    s = np.nan_to_num(score.astype(np.float32), nan=-np.inf)
    pred, pos = s >= t, gt == 1
    valid = gt >= 0
    near = binary_dilation(pos, structure=_EIGHT, iterations=2)
    lab, n = cc_label(pos, structure=_EIGHT)
    hit = np.zeros(n + 1, bool)
    hit[np.unique(lab[pred & pos])] = True
    missed_event = pos & ~hit[lab]
    fn = pos & ~pred
    hist, totals = histogram(score.astype(np.float32), gt, edges)
    return hist, totals, {
        "tp": int((pred & pos).sum()), "fp": int((pred & valid & ~pos).sum()), "fn": int(fn.sum()),
        "tp_conf4": int((pred & pos & (conf == 4)).sum()), "pos_conf4": int((pos & (conf == 4)).sum()),
        "tp_conf23": int((pred & pos & (conf < 4)).sum()), "pos_conf23": int((pos & (conf < 4)).sum()),
        "fp_boundary": int((pred & valid & ~pos & near).sum()), "fp_far": int((pred & valid & ~pos & ~near).sum()),
        "fn_missed_event": int((fn & missed_event).sum()), "fn_partial": int((fn & ~missed_event).sum()),
        "pred_px_default": int(((s >= t_default) & valid).sum()), "pred_px": int((pred & valid).sum()),
        "ref_px": int(pos.sum())}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default=P.SPLIT_SCHEME)
    p.add_argument("--data_percentage", type=float, default=1.0)
    p.add_argument("--models", nargs="+", default=None, choices=ORDER)
    args = p.parse_args()

    out_dir = paths.tables_dir(args.split, args.data_percentage)
    sel = pd.read_csv(os.path.join(out_dir, "selection.csv"))
    sel = sel[sel.model.isin(args.models or ORDER)].sort_values("model", key=lambda m: m.map(ORDER.index))
    attrs = pd.read_csv(os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_attributes.csv")).set_index("sample_id")
    eco = pd.read_csv(os.path.join(paths.ARTIFACTS_DIR, "analysis", "tile_ecoregions.csv")).set_index("sample_id")
    attrs["biome"] = eco.biome_name.reindex(attrs.index).str.replace("Tropical & Subtropical ", "").fillna("unknown")
    attrs["cloud"] = pd.cut(attrs.cloud_mean, CLOUD_BINS, labels=CLOUD_NAMES, right=False).astype(str)
    # Dates that cross New Year (day of year decreases): TSViT's day-of-year encoding cannot order them.
    doy = attrs[["doy_before", "doy_during1", "doy_during2", "doy_after"]].to_numpy()
    attrs["year_crossing"] = np.where((doy[:, 1:] < doy[:, :-1]).any(1), "crosses New Year", "within one year")
    strata, errors, area = [], [], []
    for split in SPLITS:
        lab = labels(get_samples(split, args.split, 1.0))
        for row in sel.itertuples():
            for run_dir in row.run_dirs.split():
                run_dir = os.path.join(paths.REPO_ROOT, run_dir)
                maps_path = os.path.join(run_dir, f"score_maps_{split}.npz")
                if not os.path.exists(maps_path) or not os.path.exists(os.path.join(run_dir, "cutoff.json")):
                    print(f"skipping {run_dir} ({split}): score maps or cutoff.json missing")
                    continue
                z = np.load(maps_path)
                t = json.load(open(os.path.join(run_dir, "cutoff.json")))["threshold"]
                t0 = float(runs.read_record(run_dir).get("threshold", 0.0))
                edges = edges_for(row.model)
                per_tile = {}
                for tile, score in zip(z["tiles"], z["scores"]):
                    gt, conf = lab[tile]
                    per_tile[tile] = tile_stats(score, gt, conf, t, t0, edges)
                tiles = list(per_tile)
                a = attrs.loc[tiles]
                base = {"model": row.display_name, "split": split, "run": run_dir}
                for col in STRATA:
                    for value, idx in a.groupby(col).groups.items():
                        hist = sum(per_tile[k][0] for k in idx)
                        tot = sum(per_tile[k][1] for k in idx)
                        c = pd.DataFrame([per_tile[k][2] for k in idx]).sum()
                        prec, rec, _ = curve(hist, tot)
                        strata.append({**base, "stratum": col, "value": str(value), "tiles": len(idx),
                                       "loss_px": int(c.ref_px), "AP": average_precision(prec, rec),
                                       "dice": 2 * c.tp / max(2 * c.tp + c.fp + c.fn, 1)})
                c = pd.DataFrame([v[2] for v in per_tile.values()])
                s = c.sum()
                errors.append({**base, "recall_conf4": s.tp_conf4 / max(s.pos_conf4, 1),
                               "recall_conf23": s.tp_conf23 / max(s.pos_conf23, 1),
                               "fp_boundary_share": s.fp_boundary / max(s.fp, 1),
                               "fn_missed_event_share": s.fn_missed_event / max(s.fn, 1),
                               "fp_px": s.fp, "fn_px": s.fn})
                for cut, col in (("tuned", "pred_px"), ("default", "pred_px_default")):
                    x, y = c.ref_px.to_numpy() * HA_PER_PX, c[col].to_numpy() * HA_PER_PX
                    slope = float((x * y).sum() / max((x * x).sum(), 1e-9))  # through the origin
                    r2 = 1 - ((y - x) ** 2).sum() / max(((x - x.mean()) ** 2).sum(), 1e-9)  # vs the reference spread
                    area.append({**base, "cutoff": cut, "ref_ha": x.sum(), "pred_ha": y.sum(),
                                 "area_ratio": y.sum() / max(x.sum(), 1e-9), "slope": slope,
                                 "r2_vs_identity": r2, "mae_ha_per_tile": float(np.abs(y - x).mean())})

    pd.set_option("display.width", 220)
    keys = ["split", "model"]
    st = pd.DataFrame(strata).groupby(keys + ["stratum", "value"], sort=False).mean(numeric_only=True).reset_index()
    er = pd.DataFrame(errors).groupby(keys, sort=False).mean(numeric_only=True).reset_index()
    ar = pd.DataFrame(area).groupby(keys + ["cutoff"], sort=False).mean(numeric_only=True).reset_index()
    for name, df in (("strata", st), ("errors", er), ("area", ar)):
        df.to_csv(os.path.join(out_dir, f"analysis_{name}.csv"), index=False)
    for split in SPLITS:
        for col in STRATA:
            x = st[(st.split == split) & (st.stratum == col)]
            print(f"\n== {split}: Dice at the tuned cutoff by {col} (loss px in brackets per value)")
            piv = x.pivot(index="model", columns="value", values="dice").reindex(x.model.unique())
            piv.columns = [f"{v} ({int(x[x.value == v].loss_px.iloc[0]):,})" for v in piv.columns]
            print(piv.round(3).to_string())
        print(f"\n== {split}: error breakdown at the tuned cutoff")
        print(er[er.split == split].drop(columns="split").round(3).to_string(index=False))
        print(f"\n== {split}: loss area, predicted vs reference")
        print(ar[ar.split == split].drop(columns="split").round(3).to_string(index=False))
    print(f"\nwrote {os.path.relpath(out_dir, paths.REPO_ROOT)}/analysis_{{strata,errors,area}}.csv")


if __name__ == "__main__":
    main()
