"""Spatial split (summary section 2): spatially separated, regionally balanced, no tile dropped.

Separation: tiles within GAP grid cells (Chebyshev, ~6.7 km per cell) are linked into clusters and whole
clusters are assigned, so every validation/test tile is > GAP empty cells (~27 km) from every training
tile. Clusters above --max_eval_cluster tiles (four deforestation fronts) stay in training.

Balance: tiles are grouped into --regions regions by k-means on (lon, lat). Within each region, clusters
are ranked by loss density and dealt 8/1/1 in rank groups of 10, then rebalanced toward 10% of the
region's tiles for validation and for test. Out of --search candidates (then --refine local-search
steps), the split kept is the one whose validation and test best match training in: per-region share of
tiles and of loss pixels, overall loss-pixel fraction, conf-4 share, and the 80/10/10 size; and
validation matches test in share of tiles and of loss pixels by cluster size (1, 2-5, 6-20, 21-150).

The defaults reproduce split/nrt_spatial_gap3_v2.json exactly from split/tiles.csv (row order matters:
it fixes cluster ids and the k-means initialization).

Input:  split/tiles.csv (split/build_tile_table.py)
Output: split/nrt_spatial_gap{GAP}_v2.json, split/tiles_spatial_gap{GAP}_v2.csv (with cluster and region),
        split/balance_spatial_gap{GAP}_v2.txt, split/map_spatial_gap{GAP}_v2.png
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

SPLITS = ("training", "validation", "testing")
HERE = os.path.dirname(os.path.abspath(__file__))

parser = argparse.ArgumentParser()
parser.add_argument("--gap", type=int, default=3)
parser.add_argument("--max_eval_cluster", type=int, default=150)
parser.add_argument("--regions", type=int, default=6)
parser.add_argument("--seed", type=int, default=5)
parser.add_argument("--search", type=int, default=1000)
parser.add_argument("--refine", type=int, default=150000, help="local-search steps after the random search")
parser.add_argument("--tiles", default=os.path.join(HERE, "tiles.csv"))
parser.add_argument("--out_dir", default=HERE)
args = parser.parse_args()

d = pd.read_csv(args.tiles).drop(columns=["split"], errors="ignore")
pairs = cKDTree(np.c_[d.r, d.c].astype(float)).query_pairs(r=args.gap + 0.5, p=np.inf, output_type="ndarray")
adj = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(d), len(d)))
_, d["cluster"] = connected_components(adj, directed=False)
d["region"] = KMeans(args.regions, n_init=20, random_state=0).fit_predict(np.c_[d.lon, d.lat])

c = d.groupby("cluster").agg(n=("sample_id", "size"), pos=("pos_px", "sum"), conf4=("conf4_px", "sum"),
                             region=("region", lambda r: r.mode().iloc[0])).reset_index()
c["density"] = c.pos / (c.n * 224 * 224)
big = (c.n > args.max_eval_cluster).to_numpy()
n_reg = args.regions
reg = c.region.to_numpy()
n, pos, conf4 = c.n.to_numpy(), c.pos.to_numpy(), c.conf4.to_numpy()
region_tiles = np.bincount(reg, weights=n, minlength=n_reg)
# Cluster-size class (single tile, 2-5, 6-20, 21-150): validation and test should get the same mix of
# isolated tiles and clumps. Training cannot match them here, because the giant clusters stay in training.
SIZE_EDGES = [1, 5, 20]
size_cls = np.searchsorted(SIZE_EDGES, n)  # 0: 1 tile, 1: 2-5, 2: 6-20, 3: 21+
n_size = len(SIZE_EDGES) + 1


def make_candidate(rng):
    s = np.zeros(len(c), dtype=int)  # 0 train, 1 val, 2 test
    for r in range(n_reg):
        idx = np.where((reg == r) & ~big)[0]
        idx = idx[np.argsort(-c.density.to_numpy()[idx], kind="stable")]
        for i in range(0, len(idx), 10):
            group = rng.permutation(idx[i:i + 10])
            s[group[8:9]] = 1
            s[group[9:10]] = 2
        target = 0.1 * region_tiles[r]
        for _ in range(500):  # move small clusters toward 10% / 10% of the region's tiles
            cnt = np.array([n[idx][s[idx] == k].sum() for k in range(3)], dtype=float)
            dev = cnt - np.array([region_tiles[r] - 2 * target, target, target])
            over, under = int(np.argmax(dev)), int(np.argmin(dev))
            room = min(dev[over], -dev[under])
            cand = idx[(s[idx] == over) & (n[idx] <= room)]
            if room < 2 or len(cand) == 0:
                break
            s[rng.choice(cand)] = under
    return s


def profile(s):
    out = {}
    for k in range(3):
        m = s == k
        tiles, loss = n[m].sum(), pos[m].sum()
        out[k] = {
            "tiles": tiles, "share": tiles / n.sum(), "pos_frac": loss / (tiles * 224 * 224),
            "conf4": conf4[m].sum() / max(loss, 1),
            "reg_tiles": np.bincount(reg[m], weights=n[m], minlength=n_reg) / max(tiles, 1),
            "reg_loss": np.bincount(reg[m], weights=pos[m], minlength=n_reg) / max(loss, 1),
            "size_tiles": np.bincount(size_cls[m], weights=n[m], minlength=n_size) / max(tiles, 1),
            "size_loss": np.bincount(size_cls[m], weights=pos[m], minlength=n_size) / max(loss, 1),
        }
    return out


def imbalance(s):
    p = profile(s)
    t = p[0]
    score = 0.0
    for k in (1, 2):
        e = p[k]
        score += np.abs(e["reg_tiles"] - t["reg_tiles"]).sum() + np.abs(e["reg_loss"] - t["reg_loss"]).sum()
        score += abs(e["pos_frac"] / t["pos_frac"] - 1) + abs(e["conf4"] / t["conf4"] - 1) + 10 * abs(e["share"] - 0.1)
    score += np.abs(p[1]["size_tiles"] - p[2]["size_tiles"]).sum() + np.abs(p[1]["size_loss"] - p[2]["size_loss"]).sum()
    return score


rng = np.random.default_rng(args.seed)
best = None
scores = []
for _ in range(args.search):
    s = make_candidate(rng)
    sc = imbalance(s)
    scores.append(sc)
    if best is None or sc < best[0]:
        best = (sc, s)
best_score, s = best

# Local search from the best candidate: move one cluster to another split, or swap two clusters of the
# same region between splits; keep any change that lowers the imbalance.
movable = np.where(~big)[0]
for _ in range(args.refine):
    t = s.copy()
    i = rng.choice(movable)
    if rng.random() < 0.5:
        t[i] = rng.choice([k for k in range(3) if k != s[i]])
    else:
        same = movable[(reg[movable] == reg[i]) & (s[movable] != s[i])]
        if len(same) == 0:
            continue
        j = rng.choice(same)
        t[i], t[j] = s[j], s[i]
    sc = imbalance(t)
    if sc < best_score:
        best_score, s = sc, t
c["split"] = [SPLITS[k] for k in s]
d = d.merge(c[["cluster", "split"]], on="cluster")

# Separation check: every validation/test tile is more than GAP cells from every training tile.
tr = d[d.split == "training"]
ev = d[d.split != "training"]
dist = cKDTree(np.c_[tr.r, tr.c].astype(float)).query(np.c_[ev.r, ev.c].astype(float), p=np.inf)[0]
assert dist.min() > args.gap, f"separation violated: min Chebyshev distance {dist.min()}"
km = cKDTree(np.c_[tr.r, tr.c].astype(float)).query(np.c_[ev.r, ev.c].astype(float))[0] * 6.7

# Report.
lines = [f"spatial_gap{args.gap}_v2: {len(c)} clusters, {big.sum()} giant clusters (> {args.max_eval_cluster} tiles) kept in training, "
         f"{n_reg} k-means regions; best of {args.search} + {args.refine} local-search steps: imbalance {best_score:.3f} (median random candidate {np.median(scores):.3f})",
         f"min eval-to-train distance {dist.min():.0f} cells; median {np.median(km):.0f} km; tiles dropped: 0", ""]
g = d.groupby("split")
summary = pd.DataFrame({
    "tiles": g.size(), "clusters": g.cluster.nunique(),
    "loss px frac %": 100 * g.pos_px.sum() / (g.size() * 224 * 224),
    "conf4 share": g.conf4_px.sum() / g.pos_px.sum(),
}).loc[list(SPLITS)]
lines += [summary.round(3).to_string(), ""]
centers = d.groupby("region")[["lat", "lon"]].mean().round(1)
for what, col in (("share of tiles by region", None), ("share of loss pixels by region", "pos_px")):
    tab = (pd.crosstab(d.region, d.split, normalize="columns") if col is None else
           pd.crosstab(d.region, d.split, values=d[col], aggfunc="sum", normalize="columns"))
    tab = tab[list(SPLITS)]
    tab.index = [f"region {r} ({centers.loc[r, 'lat']}, {centers.loc[r, 'lon']})" for r in tab.index]
    lines += [what, tab.round(3).to_string(), ""]
d["cluster_size"] = pd.cut(d.groupby("cluster").sample_id.transform("size"), [0, 1, 5, 20, 150, 10**6],
                          labels=["single tile", "2-5", "6-20", "21-150", ">150 (giant)"])
for what, col in (("share of tiles by cluster size", None), ("share of loss pixels by cluster size", "pos_px")):
    tab = (pd.crosstab(d.cluster_size, d.split, normalize="columns") if col is None else
           pd.crosstab(d.cluster_size, d.split, values=d[col], aggfunc="sum", normalize="columns"))
    lines += [what, tab[list(SPLITS)].round(3).to_string(), ""]
d = d.drop(columns="cluster_size")
report = "\n".join(lines)
print(report)
open(os.path.join(args.out_dir, f"balance_spatial_gap{args.gap}_v2.txt"), "w").write(report + "\n")

out = {
    "description": f"Regionally balanced cluster split: tiles within {args.gap} grid cells linked; whole clusters assigned "
                   f"80/10/10 within {n_reg} k-means (lon, lat) regions so validation/test match training in per-region "
                   f"tile and loss-pixel shares; validation/test > {args.gap} empty cells (~{(args.gap + 1) * 6.7:.0f} km) "
                   f"from training. Clusters > {args.max_eval_cluster} tiles stay in training. No tiles dropped.",
    "gap_cells": args.gap, "regions": n_reg, "seed": args.seed, "imbalance": float(best_score),
    "split": dict(zip(d.sample_id, d.split)),
}
path = os.path.join(args.out_dir, f"nrt_spatial_gap{args.gap}_v2.json")
json.dump(out, open(path, "w"), indent=1)
d.to_csv(os.path.join(args.out_dir, f"tiles_spatial_gap{args.gap}_v2.csv"), index=False)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(9, 8))
for split, color, size in (("training", "#c8c8c8", 4), ("validation", "#1f77b4", 9), ("testing", "#d62728", 9)):
    x = d[d.split == split]
    ax.scatter(x.lon, x.lat, s=size, c=color, label=f"{split} ({len(x)})", linewidths=0)
for r, row in centers.iterrows():
    ax.annotate(f"R{r}", (row.lon, row.lat), fontsize=12, weight="bold")
ax.set_xlabel("lon"); ax.set_ylabel("lat"); ax.legend(); ax.set_title(f"spatial_gap{args.gap}_v2")
fig.savefig(os.path.join(args.out_dir, f"map_spatial_gap{args.gap}_v2.png"), dpi=120, bbox_inches="tight")
print("wrote", path)
