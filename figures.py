"""Figures of the v3 report (docs/results/v3_2026-12-07/), drawn only from the result tables and run
outputs, so rerunning the evaluation chain and then this script keeps the figures in step. CPU.

Inputs (spatial split, 100% data unless noted):
  split/tiles_<split>.csv                              Fig 1 (tile locations, clusters, loss rate, split gap)
  selection.csv, pr_summary.csv, report_summary.csv    Fig 2 (PR curves from each run's scores_testing.npz)
  runs' tile_counts_testing_tuned.csv + tile_attributes.csv, tile_ecoregions.csv, phenology_tiles.csv
                                                       Fig 3a-c (test Dice at the tuned cutoff per stratum;
                                                       per run pooled over the stratum's tiles, mean over seeds)
  pr_matched.csv (50% precision)                       Fig 3d
  analysis_errors.csv                                  Fig 3e-f
  report_summary.csv at 10/20/50/100%                  Fig 4
  runs' score_maps_testing.npz + cutoff.json (seed 0), HLS + labels   Fig 5 (chips listed in GALLERY)

Also writes, next to the 100% tables:
  figure_strata.csv          the values plotted in Fig 3a-c
  analysis_area_matched.csv  loss area and Dice on test at a cutoff matching predicted to reference area on
                             validation (per run, mean ± sd over seeds)

  python figures.py [--only fig1 fig2 fig3 fig4 fig5 area] [--out docs/results/v3_2026-12-07]
Needs rsvg-convert (SVG -> PNG).
"""
import argparse
import base64
import json
import os
import struct
import subprocess
import tempfile
import zlib

import numpy as np
import pandas as pd

from forestloss import paths
from forestloss import protocol as P
from forestloss.data import TILE_SIZE, get_samples, load_label
from forestloss.spectral import read_hls

FONT = "Liberation Sans, DejaVu Sans, Helvetica, Arial, sans-serif"
# Okabe-Ito colorblind-safe palette
C_PN, C_100, C_UTAE, C_SCR = "#0072B2", "#56B4E9", "#E69F00", "#D55E00"
C_CNN2, C_SCR2, C_TSVIT, C_LGB, C_SPEC = "#F0B941", "#E58B5B", "#CC79A7", "#009E73", "#7F7F7F"
AX_COL, GRID_COL = "#111111", "#D9D9D9"

PN, PN100, UTAE, SCR = ("Prithvi-300M (pretraining norm)", "Prithvi-100M (pretraining norm)", "U-TAE",
                        "Prithvi-300M (scratch)")
LGB, DNBR = "LightGBM (per pixel)", "dNBR (max drop)"
CLOUD_BINS, CLOUD_NAMES = (0, 0.1, 0.3, 0.5, 1.01), ("<10%", "10–30%", "30–50%", ">50%")
BROWN_MIN_CLEAR_PX = 1000  # tiles with fewer clear background pixels: browning not measurable ("Cloudy")
REGION_SHORT = {0: "Southern Amazon", 1: "SW Amazon", 2: "Guiana Shield", 3: "Eastern Amazon",
                4: "NW Amazon", 5: "Chiquitano–Pantanal"}
GALLERY = [  # (category title, tiles, caption kind)
    ("1. Clear Moist Forest", ["r219_c303", "r253_c371", "r139_c204"], "browning"),
    ("2. Heavy Wet-Season Cloud", ["r196_c143", "r431_c305", "r292_c435"], "cloud"),
    ("3. Moderate Seasonal Browning", ["r217_c311", "r221_c310", "r142_c068"], "browning"),
    ("4. Dry-Season Dry Forest (Failure Mode)", ["r032_c342", "r030_c325", "r031_c334"], "browning"),
]


# ----------------------------------------------------------------------------- data
def table(name, dp=1.0):
    return pd.read_csv(os.path.join(paths.tables_dir(P.SPLIT_SCHEME, dp), name))


SEL = None


def run_dirs(display_name):
    return [os.path.join(paths.REPO_ROOT, d) for d in SEL.loc[display_name, "run_dirs"].split()]


_COUNTS = {}


def tile_counts(run_dir):
    if run_dir not in _COUNTS:
        _COUNTS[run_dir] = pd.read_csv(os.path.join(run_dir, "tile_counts_testing_tuned.csv")).set_index("tile")
    return _COUNTS[run_dir]


def stratum_dice(display_name, tiles):
    """Test Dice at the tuned cutoff pooled over `tiles`, per run, mean over seeds; and the loss px."""
    out, loss = [], 0
    for rd in run_dirs(display_name):
        c = tile_counts(rd).reindex(tiles).dropna()[["tp", "fp", "fn"]].sum()
        out.append(2 * c.tp / max(2 * c.tp + c.fp + c.fn, 1))
        loss = int(c.tp + c.fn)
    return float(np.mean(out)), loss


def test_tiles():
    """Per test tile: region, biome (short), season, cloud, browning (as analysis.py / phenology.py)."""
    t = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{P.SPLIT_SCHEME}.csv")).set_index("sample_id")
    t = t[t.split == "testing"]
    an = os.path.join(paths.ARTIFACTS_DIR, "analysis")
    attrs = pd.read_csv(os.path.join(an, "tile_attributes.csv")).set_index("sample_id")
    eco = pd.read_csv(os.path.join(an, "tile_ecoregions.csv")).set_index("sample_id")
    t["biome"] = (eco.biome_name.reindex(t.index).str.replace("Tropical & Subtropical ", "")
                  .str.replace(" Broadleaf Forests", " forest").fillna("unknown"))
    t = t.join(attrs[["season", "cloud_mean", "cloud_after"]])
    t["cloud"] = pd.cut(t.cloud_mean, CLOUD_BINS, labels=CLOUD_NAMES, right=False).astype(str)
    ph = pd.read_csv(os.path.join(an, "phenology_tiles.csv"),
                     usecols=["split", "sample_id", "bg_clear_px", "browning_share_gt_0.1"])
    ph = ph[ph.split == "testing"].drop_duplicates("sample_id").set_index("sample_id")
    t = t.join(ph[["bg_clear_px", "browning_share_gt_0.1"]])
    b = t["browning_share_gt_0.1"]
    t["browning"] = np.select([t.bg_clear_px.fillna(0) < BROWN_MIN_CLEAR_PX, b < 0.1, b < 0.3, b < 0.5],
                              ["Cloudy", "<10%", "10–30%", "30–50%"], ">50%")
    return t


# ----------------------------------------------------------------------------- drawing helpers
def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def save_svg_png(svg, name, out_dir, scale=2.2):
    png = os.path.join(out_dir, name + ".png")
    with tempfile.NamedTemporaryFile("w", suffix=".svg", delete=False) as f:
        f.write("\n".join(svg))
    try:
        subprocess.check_call(["rsvg-convert", "-z", str(scale), "-o", png, f.name])
    finally:
        os.remove(f.name)
    print("wrote", os.path.relpath(png, paths.REPO_ROOT))


def draw_axes_box(svg, x0, y0, w, h, full_box=False):
    svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0}" y2="{y0+h}" stroke="{AX_COL}" stroke-width="1.1"/>')
    svg.append(f'<line x1="{x0}" y1="{y0+h}" x2="{x0+w}" y2="{y0+h}" stroke="{AX_COL}" stroke-width="1.1"/>')
    if full_box:
        svg.append(f'<line x1="{x0}" y1="{y0}" x2="{x0+w}" y2="{y0}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<line x1="{x0+w}" y1="{y0}" x2="{x0+w}" y2="{y0+h}" stroke="{AX_COL}" stroke-width="1.0"/>')


def svg_open(W, H, xlink=False):
    ns = ' xmlns:xlink="http://www.w3.org/1999/xlink"' if xlink else ""
    return [f'<svg xmlns="http://www.w3.org/2000/svg"{ns} width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
            f'<rect width="{W}" height="{H}" fill="#FFFFFF"/>']


# ----------------------------------------------------------------------------- Fig 1
def haversine_min_km(a, b):
    """Smallest great-circle distance (km) from any point of a to any point of b; (lon, lat) degrees."""
    la1, lo1 = np.radians(a[:, 1])[:, None], np.radians(a[:, 0])[:, None]
    la2, lo2 = np.radians(b[:, 1])[None], np.radians(b[:, 0])[None]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return float((2 * 6371.0 * np.arcsin(np.sqrt(h))).min())


def make_fig1(out_dir):
    tiles = pd.read_csv(os.path.join(paths.SPLIT_DIR, f"tiles_{P.SPLIT_SCHEME}.csv"))
    n = tiles.split.value_counts()
    clusters = tiles.groupby("split").cluster.nunique()
    loss_rate = tiles.groupby("split").pos_px.sum() / (n * TILE_SIZE ** 2) * 100
    xy = {s: g[["lon", "lat"]].to_numpy() for s, g in tiles.groupby("split")}
    gap = min(haversine_min_km(xy["validation"], xy["training"]), haversine_min_km(xy["testing"], xy["training"]),
              haversine_min_km(xy["validation"], xy["testing"]))

    W, H = 880, 440
    mx0, my0, mw, mh = 62, 26, 440, 365
    lon_min, lon_max, lat_min, lat_max = -79.5, -44.5, -21.0, 12.0

    def proj(lon, lat):
        return mx0 + (lon - lon_min) / (lon_max - lon_min) * mw, my0 + (lat_max - lat) / (lat_max - lat_min) * mh

    svg = svg_open(W, H)
    svg.append(f'<rect x="{mx0}" y="{my0}" width="{mw}" height="{mh}" fill="#FFFFFF" stroke="{AX_COL}" stroke-width="1.1"/>')
    for lon in (-75, -65, -55, -45):
        x, _ = proj(lon, lat_min)
        svg.append(f'<line x1="{x:.1f}" y1="{my0}" x2="{x:.1f}" y2="{my0+mh}" stroke="#EAEAEA" stroke-width="0.7"/>')
        svg.append(f'<line x1="{x:.1f}" y1="{my0+mh}" x2="{x:.1f}" y2="{my0+mh+5}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{x:.1f}" y="{my0+mh+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{AX_COL}">{abs(lon)}°W</text>')
    for lat in (-20, -10, 0, 10):
        _, y = proj(lon_min, lat)
        dash = ' stroke-dasharray="4,3"' if lat == 0 else ""
        scol = "#BDBDBD" if lat == 0 else "#EAEAEA"
        svg.append(f'<line x1="{mx0}" y1="{y:.1f}" x2="{mx0+mw}" y2="{y:.1f}" stroke="{scol}" stroke-width="0.8"{dash}/>')
        svg.append(f'<line x1="{mx0-5}" y1="{y:.1f}" x2="{mx0}" y2="{y:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
        lbl = "0°" if lat == 0 else (f"{lat}°N" if lat > 0 else f"{abs(lat)}°S")
        svg.append(f'<text x="{mx0-8}" y="{y+4:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{AX_COL}">{lbl}</text>')
    svg.append(f'<text x="{mx0+mw/2:.1f}" y="{my0+mh+38}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{AX_COL}">Longitude</text>')
    svg.append(f'<text x="18" y="{my0+mh/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{AX_COL}" transform="rotate(-90 18 {my0+mh/2:.1f})">Latitude</text>')

    for split, col, rad, op in [("training", "#BDBDBD", 1.5, 0.8), ("validation", C_PN, 2.3, 0.9), ("testing", C_SCR, 2.5, 0.95)]:
        svg.append(f'<g fill="{col}" fill-opacity="{op}">')
        for lon, lat in xy[split]:
            x, y = proj(lon, lat)
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{rad}"/>')
        svg.append("</g>")

    reg_pos = {0: (-56.8, -9.0), 1: (-70.6, -9.0), 2: (-61.0, 4.7), 3: (-50.5, -4.0), 4: (-73.2, 3.0), 5: (-61.8, -15.3)}
    for r, (lon, lat) in reg_pos.items():
        x, y = proj(lon, lat)
        svg.append(f'<rect x="{x-13:.1f}" y="{y-9:.1f}" width="26" height="17" fill="#FFFFFF" fill-opacity="0.88" stroke="{AX_COL}" stroke-width="0.7"/>')
        svg.append(f'<text x="{x:.1f}" y="{y+3.5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11" font-weight="bold" fill="{AX_COL}">R{r}</text>')

    lx, ly = mx0 + mw - 144, my0 + 8
    svg.append(f'<rect x="{lx}" y="{ly}" width="136" height="66" fill="#FFFFFF" fill-opacity="0.95" stroke="{AX_COL}" stroke-width="0.8"/>')
    for idx, (lbl, col, r) in enumerate([(f"Train ({n['training']:,})", "#9E9E9E", 3.0),
                                         (f"Val ({n['validation']:,})", C_PN, 3.4), (f"Test ({n['testing']:,})", C_SCR, 3.4)]):
        yy = ly + 19 + idx * 19
        svg.append(f'<circle cx="{lx+14}" cy="{yy-4}" r="{r}" fill="{col}"/>')
        svg.append(f'<text x="{lx+26}" y="{yy}" font-family="{FONT}" font-size="11" fill="{AX_COL}">{lbl}</text>')

    tx0, tw = 530, 325
    svg.append(f'<text x="{tx0}" y="42" font-family="{FONT}" font-size="12.5" font-weight="bold" fill="{AX_COL}">Stratified Ecological Regions (RESOLVE)</text>')
    svg.append(f'<line x1="{tx0}" y1="54" x2="{tx0+tw}" y2="54" stroke="{AX_COL}" stroke-width="1.3"/>')
    svg.append(f'<text x="{tx0+4}" y="70" font-family="{FONT}" font-size="10.5" font-weight="bold" fill="{AX_COL}">ID</text>')
    svg.append(f'<text x="{tx0+36}" y="70" font-family="{FONT}" font-size="10.5" font-weight="bold" fill="{AX_COL}">Region &amp; dominant ecoregions</text>')
    svg.append(f'<text x="{tx0+tw-4}" y="70" text-anchor="end" font-family="{FONT}" font-size="10.5" font-weight="bold" fill="{AX_COL}">Test</text>')
    svg.append(f'<line x1="{tx0}" y1="78" x2="{tx0+tw}" y2="78" stroke="{AX_COL}" stroke-width="0.8"/>')
    test_per_region = tiles[tiles.split == "testing"].region.value_counts()
    reg_info = [  # names describe the dominant RESOLVE ecoregions of each region
        ("Southern Amazon arc", "Mato Grosso dry / Madeira–Tapajós"),
        ("Southwestern Amazon", "Purus–Madeira / SW Amazon moist"),
        ("Guiana Shield mosaic", "Guianan piedmont &amp; savanna"),
        ("Eastern Amazon", "Tapajós–Xingu / Tocantins"),
        ("Northwestern Amazon", "Caquetá moist / Maracaibo dry"),
        ("Chiquitano–Pantanal", "Chiquitano dry forest &amp; Pantanal"),
    ]
    for r, (name, sub) in enumerate(reg_info):
        yy = 100 + r * 44
        svg.append(f'<text x="{tx0+4}" y="{yy}" font-family="{FONT}" font-size="11" font-weight="bold" fill="{AX_COL}">R{r}</text>')
        svg.append(f'<text x="{tx0+36}" y="{yy}" font-family="{FONT}" font-size="11" font-weight="bold" fill="{AX_COL}">{name}</text>')
        svg.append(f'<text x="{tx0+36}" y="{yy+14}" font-family="{FONT}" font-size="9.8" fill="#555555">{sub}</text>')
        svg.append(f'<text x="{tx0+tw-4}" y="{yy}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{AX_COL}">{test_per_region.get(r, 0)}</text>')
    svg.append(f'<line x1="{tx0}" y1="358" x2="{tx0+tw}" y2="358" stroke="{AX_COL}" stroke-width="1.3"/>')
    svg.append(f'<text x="{tx0+2}" y="376" font-family="{FONT}" font-size="10" fill="#444444">Clusters: {clusters["training"]} train / '
               f'{clusters["validation"]} val / {clusters["testing"]} test (≥ {int(gap)} km gap)</text>')
    svg.append(f'<text x="{tx0+2}" y="391" font-family="{FONT}" font-size="10" fill="#444444">Loss rate: {loss_rate["training"]:.2f}% train / '
               f'{loss_rate["validation"]:.2f}% val / {loss_rate["testing"]:.2f}% test</text>')
    svg.append("</svg>")
    save_svg_png(svg, "fig1_study_area", out_dir)


# ----------------------------------------------------------------------------- Fig 2
def pr_points(display_name):
    """Test PR curve pooled over seeds and tiles, thinned to recall steps of 0.01. Recall counts every loss
    pixel (totals), including ones a baseline leaves unscored, as pr_curves.py does."""
    hist, pos = None, 0
    for rd in run_dirs(display_name):
        z = np.load(os.path.join(rd, "scores_testing.npz"))
        h = z["hist"].astype(np.int64).sum(0)  # (2 [no loss, loss], bins)
        hist = h if hist is None else hist + h
        pos += int(z["totals"].sum(0)[1])
    fp, tp = hist[:, ::-1].cumsum(1)
    pts, last_r = [], -1.0
    for k in range(len(tp)):
        if tp[k] + fp[k] == 0:
            continue
        r, p = tp[k] / pos, tp[k] / (tp[k] + fp[k])
        if r - last_r >= 0.01 or k == len(tp) - 1:
            pts.append((r, p))
            last_r = r
    return pts


def make_fig2(out_dir):
    pr = table("pr_summary.csv").query("split == 'testing'").set_index("model")
    rep = table("report_summary.csv").query("split == 'testing'").set_index("model")
    W, H = 940, 395
    svg = svg_open(W, H)
    ax0, ay0, aw, ah = 62, 34, 360, 300
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="20" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="bold" fill="{AX_COL}">(a) Precision–Recall Curves (Test)</text>')
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        x, y = ax0 + tick * aw, ay0 + (1 - tick) * ah
        if tick > 0:
            svg.append(f'<line x1="{x:.1f}" y1="{ay0}" x2="{x:.1f}" y2="{ay0+ah}" stroke="{GRID_COL}" stroke-width="0.7" stroke-dasharray="2,2"/>')
            svg.append(f'<line x1="{ax0}" y1="{y:.1f}" x2="{ax0+aw}" y2="{y:.1f}" stroke="{GRID_COL}" stroke-width="0.7" stroke-dasharray="2,2"/>')
        svg.append(f'<line x1="{x:.1f}" y1="{ay0+ah}" x2="{x:.1f}" y2="{ay0+ah+4}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{x:.1f}" y="{ay0+ah+17}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{AX_COL}">{tick:.1f}</text>')
        svg.append(f'<line x1="{ax0-4}" y1="{y:.1f}" x2="{ax0}" y2="{y:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{ax0-8}" y="{y+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" fill="{AX_COL}">{tick:.1f}</text>')
    draw_axes_box(svg, ax0, ay0, aw, ah)
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+38}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{AX_COL}">Recall</text>')
    svg.append(f'<text x="18" y="{ay0+ah/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{AX_COL}" transform="rotate(-90 18 {ay0+ah/2:.1f})">Precision</text>')

    curves = [(PN, "Prithvi-300M", C_PN, 2.3, ""), (PN100, "Prithvi-100M", C_100, 1.9, ""),
              (UTAE, "U-TAE", C_UTAE, 1.9, ""), (SCR, "Prithvi-300M (scratch)", C_SCR, 1.8, "5,3"),
              (LGB, "LightGBM", C_LGB, 1.8, ""), (DNBR, "dNBR (max drop)", C_SPEC, 1.6, "2,2")]
    for full, _, col, sw, dash in curves:
        pstr = " ".join(f"{ax0+r*aw:.1f},{ay0+(1-p)*ah:.1f}" for r, p in pr_points(full))
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{pstr}"/>')
        rp, pp = pr.loc[full, "recall_tuned"], pr.loc[full, "precision_tuned"]
        svg.append(f'<circle cx="{ax0+rp*aw:.1f}" cy="{ay0+(1-pp)*ah:.1f}" r="3.6" fill="{col}" stroke="#FFFFFF" stroke-width="1.1"/>')
    lx, ly = ax0 + aw - 186, ay0 + 6
    svg.append(f'<rect x="{lx}" y="{ly}" width="180" height="114" fill="#FFFFFF" fill-opacity="0.96" stroke="{AX_COL}" stroke-width="0.7"/>')
    for idx, (full, short, col, sw, dash) in enumerate(curves):
        yy = ly + 16 + idx * 17
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        fw = "bold" if idx == 0 else "normal"
        svg.append(f'<line x1="{lx+8}" y1="{yy-3.5}" x2="{lx+24}" y2="{yy-3.5}" stroke="{col}" stroke-width="{sw}"{d_attr}/>')
        svg.append(f'<text x="{lx+29}" y="{yy}" font-family="{FONT}" font-size="9.8" font-weight="{fw}" fill="{AX_COL}">{esc(short)}</text>')
        svg.append(f'<text x="{lx+173}" y="{yy}" text-anchor="end" font-family="{FONT}" font-size="9.8" font-weight="{fw}" fill="{AX_COL}">{pr.loc[full, "AP"]:.3f}</text>')

    bx0, by0, bw, bh = 610, 34, 295, 300
    svg.append(f'<text x="{bx0+bw/2-30:.1f}" y="20" text-anchor="middle" font-family="{FONT}" font-size="12.5" font-weight="bold" fill="{AX_COL}">(b) Test Pooled Dice (Tuned Cutoff)</text>')
    vmax = 0.62
    for tick in (0.0, 0.2, 0.4, 0.6):
        xx = bx0 + tick / vmax * bw
        if tick > 0:
            svg.append(f'<line x1="{xx:.1f}" y1="{by0}" x2="{xx:.1f}" y2="{by0+bh}" stroke="{GRID_COL}" stroke-width="0.7" stroke-dasharray="2,2"/>')
        svg.append(f'<line x1="{xx:.1f}" y1="{by0+bh}" x2="{xx:.1f}" y2="{by0+bh+4}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{xx:.1f}" y="{by0+bh+17}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="{AX_COL}">{tick:.1f}</text>')
    draw_axes_box(svg, bx0, by0, bw, bh)
    svg.append(f'<text x="{bx0+bw/2:.1f}" y="{by0+bh+38}" text-anchor="middle" font-family="{FONT}" font-size="11.5" fill="{AX_COL}">Test Pooled Dice (whiskers: ± seed sd)</text>')
    bars = [(PN, "Prithvi-300M", C_PN), (PN100, "Prithvi-100M", C_100), (UTAE, "U-TAE", C_UTAE),
            ("3D U-Net", "3D U-Net", C_CNN2), (SCR, "Prithvi-300M (scratch)", C_SCR),
            ("Prithvi-100M (scratch)", "Prithvi-100M (scratch)", C_SCR2), ("2D U-Net", "2D U-Net", C_CNN2),
            ("TSViT", "TSViT", C_TSVIT), (LGB, "LightGBM", C_LGB), (DNBR, "dNBR (max drop)", C_SPEC)]
    bars.sort(key=lambda b: -rep.loc[b[0], "pooled"])
    step, bar_h = bh / len(bars), 18
    for idx, (full, lbl, col) in enumerate(bars):
        yc = by0 + (idx + 0.5) * step
        val, sd = rep.loc[full, "pooled"], rep.loc[full, "pooled_seed_sd"]
        w_bar = val / vmax * bw
        fw = "bold" if full in (PN, PN100) else "normal"
        svg.append(f'<line x1="{bx0-4}" y1="{yc:.1f}" x2="{bx0}" y2="{yc:.1f}" stroke="{AX_COL}" stroke-width="0.9"/>')
        svg.append(f'<text x="{bx0-8}" y="{yc+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10.5" font-weight="{fw}" fill="{AX_COL}">{esc(lbl)}</text>')
        svg.append(f'<rect x="{bx0}" y="{yc-bar_h/2:.1f}" width="{w_bar:.1f}" height="{bar_h}" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')
        x_txt = bx0 + w_bar + 6
        if pd.notna(sd) and sd > 0:
            x1, x2 = bx0 + (val - sd) / vmax * bw, bx0 + (val + sd) / vmax * bw
            svg.append(f'<line x1="{x1:.1f}" y1="{yc:.1f}" x2="{x2:.1f}" y2="{yc:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
            svg.append(f'<line x1="{x2:.1f}" y1="{yc-3:.1f}" x2="{x2:.1f}" y2="{yc+3:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
            x_txt = max(x_txt, x2 + 4)
        svg.append(f'<text x="{x_txt:.1f}" y="{yc+3.5:.1f}" font-family="{FONT}" font-size="10.2" font-weight="{fw}" fill="{AX_COL}">{val:.3f}</text>')
    svg.append("</svg>")
    save_svg_png(svg, "fig2_benchmark_pr_ci", out_dir)


# ----------------------------------------------------------------------------- Fig 3
def make_bar_fig(name, y_label, groups, y_max, y_ticks, out_dir, val_fmt="{:.2f}", y_fmt="{:.1f}", x_note=None,
                 width=680, leg_items=None):
    W, H = width, 355
    x0, y0, w, h = 68, 46, W - 94, 240
    svg = svg_open(W, H)
    for tv in y_ticks:
        yy = y0 + h - tv / y_max * h
        if tv > 0:
            svg.append(f'<line x1="{x0}" y1="{yy:.1f}" x2="{x0+w}" y2="{yy:.1f}" stroke="{GRID_COL}" stroke-width="0.8" stroke-dasharray="3,2"/>')
        svg.append(f'<line x1="{x0-4}" y1="{yy:.1f}" x2="{x0}" y2="{yy:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{x0-8}" y="{yy+3.8:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{AX_COL}">{y_fmt.format(tv)}</text>')
    svg.append(f'<text x="20" y="{y0+h/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{AX_COL}" transform="rotate(-90 20 {y0+h/2:.1f})">{esc(y_label)}</text>')
    leg_items = leg_items or [("Prithvi-300M", C_PN), ("U-TAE", C_UTAE), ("Prithvi-300M (scratch)", C_SCR)]
    widths = [142 if "PN" in l else (74 if "U-TAE" in l else (162 if "scratch" in l else 120)) for l, _ in leg_items]
    lx = x0 + (w - (sum(widths) - 10)) / 2.0
    for (lbl, col), lw in zip(leg_items, widths):
        svg.append(f'<rect x="{lx:.1f}" y="14" width="12" height="10" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')
        svg.append(f'<text x="{lx+17:.1f}" y="23" font-family="{FONT}" font-size="11" fill="{AX_COL}">{esc(lbl)}</text>')
        lx += lw
    ng, nb = len(groups), len(leg_items)
    gw = w / ng
    bw = min(36 if nb == 3 else 26, (gw - 28) / float(nb))
    bar_gap = 4 if ng <= 2 else 3
    cols = [c for _, c in leg_items]
    for gi, (glbl, sublbl, vals) in enumerate(groups):
        cx = x0 + (gi + 0.5) * gw
        start_x = cx - (nb * bw + (nb - 1) * bar_gap) / 2.0
        for bi, v in enumerate(vals):
            bh = max(0.0, v / y_max * h)
            bx, by = start_x + bi * (bw + bar_gap), y0 + h - bh
            svg.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{cols[bi]}" stroke="{AX_COL}" stroke-width="0.65"/>')
            svg.append(f'<text x="{bx+bw/2:.1f}" y="{by-5:.1f}" text-anchor="middle" font-family="{FONT}" font-size="9.5" fill="{AX_COL}">{val_fmt.format(v)}</text>')
        svg.append(f'<line x1="{cx:.1f}" y1="{y0+h}" x2="{cx:.1f}" y2="{y0+h+4}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{cx:.1f}" y="{y0+h+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{AX_COL}">{esc(glbl)}</text>')
        if sublbl:
            svg.append(f'<text x="{cx:.1f}" y="{y0+h+32}" text-anchor="middle" font-family="{FONT}" font-size="9.6" fill="#555555">{esc(sublbl)}</text>')
    draw_axes_box(svg, x0, y0, w, h)
    if x_note:
        svg.append(f'<text x="{x0+w/2:.1f}" y="{H-8}" text-anchor="middle" font-family="{FONT}" font-size="10.5" fill="#444444">{esc(x_note)}</text>')
    svg.append("</svg>")
    save_svg_png(svg, name, out_dir)


def strata_groups(figure, strata, models, rows, sub):
    """[(label, sublabel, [dice per model])] for tile groups; appends the plotted values to rows."""
    groups = []
    for label, tiles in strata:
        vals = []
        for m in models:
            d, loss = stratum_dice(m, tiles)
            vals.append(d)
            rows.append({"figure": figure, "group": label, "model": m, "tiles": len(tiles), "loss_px": loss, "dice": d})
        groups.append((label, sub(len(tiles), loss), vals))
    return groups


def make_fig3(out_dir):
    t = test_tiles()
    rows, three = [], [PN, UTAE, SCR]
    idx = lambda mask: list(t.index[mask])  # noqa: E731
    kpx = lambda n, loss: f"{loss/1000:,.0f}k loss px"  # noqa: E731
    biome = [("Moist forest", idx(t.biome == "Moist forest")),
             ("Savannas", idx(t.biome == "Grasslands, Savannas & Shrublands")),
             ("Flooded sav.", idx(t.biome == "Flooded Grasslands & Savannas")),
             ("Dry forest (wet)", idx((t.biome == "Dry forest") & (t.season == "wet"))),
             ("Dry forest (dry)", idx((t.biome == "Dry forest") & (t.season == "dry")))]
    make_bar_fig("fig3a_biome_season", "Test Dice (tuned cutoff)", strata_groups("3a", biome, three, rows, kpx),
                 0.70, [0.0, 0.2, 0.4, 0.6], out_dir,
                 x_note="RESOLVE 2017 biome × season of the after date, spatial_gap3_v2 test (3-seed mean)")

    brown = [(b, idx(t.browning == b)) for b in ("<10%", "10–30%", "30–50%", ">50%")]  # Cloudy tiles left out
    make_bar_fig("fig3b_browning", "Test Dice (tuned cutoff)",
                 strata_groups("3b", brown, three, rows, lambda n, loss: f"{n} tiles"), 0.70, [0.0, 0.2, 0.4, 0.6],
                 out_dir, x_note="Share of clear background pixels with >0.1 NDVI drop (before → after)")

    moist = t.biome == "Moist forest"
    clouds = [(f"{c} cloud", idx(moist & (t.cloud == c))) for c in CLOUD_NAMES]
    make_bar_fig("fig3c_clouds", "Test Dice (tuned cutoff)",
                 strata_groups("3c", clouds, three + [DNBR], rows, lambda n, loss: f"{n} tiles ({loss/1000:,.0f}k px)"),
                 0.76, [0.0, 0.2, 0.4, 0.6], out_dir,
                 x_note=f"Mean 4-date Fmask cloud/shadow share on moist-forest test tiles ({int(moist.sum())} tiles)",
                 leg_items=[("Prithvi-300M", C_PN), ("U-TAE", C_UTAE), ("Prithvi-300M (scratch)", C_SCR),
                            ("dNBR (max drop)", C_SPEC)])
    out = os.path.join(paths.tables_dir(P.SPLIT_SCHEME, 1.0), "figure_strata.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", os.path.relpath(out, paths.REPO_ROOT))

    pm = table("pr_matched.csv")
    pm = pm[(pm.split == "testing") & np.isclose(pm.target_precision, 0.5)].set_index("model")
    sizes = [("10–24 px", "0.9–2.2 ha", "10-24"), ("25–99 px", "2.3–8.9 ha", "25-99"),
             ("100–499 px", "9–45 ha", "100-499"), ("500+ px", ">45 ha", "500+")]
    make_bar_fig("fig3d_clearing_size", "Event Recall (≥50% covered)",
                 [(a, b, [pm.loc[m, f"half_{k}"] for m in three]) for a, b, k in sizes], 0.75, [0.0, 0.2, 0.4, 0.6],
                 out_dir, x_note="Evaluated at matched 50% pixel precision on spatial_gap3_v2 test")

    er = table("analysis_errors.csv").query("split == 'testing'").set_index("model")
    make_bar_fig("fig3e_alert_confidence", "Pixel Recall (tuned cutoff)",
                 [("High-confidence alerts", "alert confidence = 4", [er.loc[m, "recall_conf4"] for m in three]),
                  ("Lower-confidence alerts", "alert confidence = 2–3", [er.loc[m, "recall_conf23"] for m in three])],
                 0.75, [0.0, 0.2, 0.4, 0.6], out_dir, width=540,
                 x_note="Test pixel recall stratified by alert label confidence (3-seed mean)")
    make_bar_fig("fig3f_error_decomposition", "Error Share",
                 [("Boundary false positives", "share of FPs within 2 px of loss",
                   [er.loc[m, "fp_boundary_share"] for m in three]),
                  ("Entirely missed clearings", "share of FNs in 0%-hit events",
                   [er.loc[m, "fn_missed_event_share"] for m in three])],
                 0.55, [0.0, 0.1, 0.2, 0.3, 0.4, 0.5], out_dir, width=540,
                 x_note="Delineation (edge) vs. detection (missed-event) error breakdown on test")


# ----------------------------------------------------------------------------- Fig 4
def make_fig4(out_dir):
    pcts, fracs = [10, 20, 50, 100], [0.1, 0.2, 0.5, 1.0]
    series = [(PN, "Prithvi-300M", C_PN, 2.4, "", "circle"), (UTAE, "U-TAE", C_UTAE, 2.0, "", "square"),
              (SCR, "Prithvi-300M (scratch)", C_SCR, 1.9, "5,3", "triangle"),
              (LGB, "LightGBM", C_LGB, 1.8, "2,2", "diamond")]
    data = {m[0]: [] for m in series}
    for dp in fracs:
        rep = table("report_summary.csv", dp).query("split == 'testing'").set_index("model")
        for full, *_ in series:
            sd = rep.loc[full, "pooled_seed_sd"]
            data[full].append((rep.loc[full, "pooled"], 0.0 if pd.isna(sd) else sd))
    W, H = 620, 380
    svg = svg_open(W, H)
    ax0, ay0, aw, ah = 68, 24, 520, 298
    lx_pos = lambda p: ax0 + 36 + (np.log10(p) - 1.0) * (aw - 72)  # noqa: E731
    ymin, ymax = 0.29, 0.56
    ly_pos = lambda v: ay0 + ah - (v - ymin) / (ymax - ymin) * ah  # noqa: E731
    for tv in (0.30, 0.35, 0.40, 0.45, 0.50, 0.55):
        yy = ly_pos(tv)
        svg.append(f'<line x1="{ax0}" y1="{yy:.1f}" x2="{ax0+aw}" y2="{yy:.1f}" stroke="{GRID_COL}" stroke-width="0.7" stroke-dasharray="2,2"/>')
        svg.append(f'<line x1="{ax0-4}" y1="{yy:.1f}" x2="{ax0}" y2="{yy:.1f}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{ax0-8}" y="{yy+3.5:.1f}" text-anchor="end" font-family="{FONT}" font-size="11" fill="{AX_COL}">{tv:.2f}</text>')
    for p in pcts:
        xx = lx_pos(p)
        svg.append(f'<line x1="{xx:.1f}" y1="{ay0+ah}" x2="{xx:.1f}" y2="{ay0+ah+4}" stroke="{AX_COL}" stroke-width="1.0"/>')
        svg.append(f'<text x="{xx:.1f}" y="{ay0+ah+18}" text-anchor="middle" font-family="{FONT}" font-size="11" fill="{AX_COL}">{p}%</text>')
    draw_axes_box(svg, ax0, ay0, aw, ah)
    ut100 = data[UTAE][-1][0]
    y_ut = ly_pos(ut100)
    svg.append(f'<line x1="{ax0}" y1="{y_ut:.1f}" x2="{ax0+aw}" y2="{y_ut:.1f}" stroke="{C_UTAE}" stroke-width="1.0" stroke-dasharray="4,3"/>')
    svg.append(f'<text x="{ax0+aw-6}" y="{y_ut-5:.1f}" text-anchor="end" font-family="{FONT}" font-size="10" fill="#9A6700">U-TAE @ 100% ({ut100:.3f})</text>')

    def marker(cx, cy, shape, col):
        if shape == "circle":
            svg.append(f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="4.2" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')
        elif shape == "square":
            svg.append(f'<rect x="{cx-3.6:.1f}" y="{cy-3.6:.1f}" width="7.2" height="7.2" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')
        elif shape == "triangle":
            svg.append(f'<polygon points="{cx:.1f},{cy-4.6:.1f} {cx-4.2:.1f},{cy+3.6:.1f} {cx+4.2:.1f},{cy+3.6:.1f}" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')
        else:
            svg.append(f'<polygon points="{cx:.1f},{cy-4.5:.1f} {cx+4.5:.1f},{cy:.1f} {cx:.1f},{cy+4.5:.1f} {cx-4.5:.1f},{cy:.1f}" fill="{col}" stroke="{AX_COL}" stroke-width="0.6"/>')

    for full, _, col, sw, dash, shp in series:
        pts = data[full]
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        pstr = " ".join(f"{lx_pos(p):.1f},{ly_pos(v):.1f}" for p, (v, _) in zip(pcts, pts))
        svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}"{d_attr} points="{pstr}"/>')
        for p, (v, sd) in zip(pcts, pts):
            xx, yy = lx_pos(p), ly_pos(v)
            if sd > 0:
                y1, y2 = ly_pos(v - sd), ly_pos(v + sd)
                svg.append(f'<line x1="{xx:.1f}" y1="{y1:.1f}" x2="{xx:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.3"/>')
                svg.append(f'<line x1="{xx-3.5:.1f}" y1="{y1:.1f}" x2="{xx+3.5:.1f}" y2="{y1:.1f}" stroke="{col}" stroke-width="1.2"/>')
                svg.append(f'<line x1="{xx-3.5:.1f}" y1="{y2:.1f}" x2="{xx+3.5:.1f}" y2="{y2:.1f}" stroke="{col}" stroke-width="1.2"/>')
            marker(xx, yy, shp, col)
            if full == PN:
                yl = ly_pos(v + sd) - 7 if sd > 0.003 else yy - 9
                svg.append(f'<text x="{xx:.1f}" y="{yl:.1f}" text-anchor="middle" font-family="{FONT}" font-size="10.2" font-weight="bold" fill="{C_PN}">{v:.3f}</text>')
    leg_x, leg_y = ax0 + 16, ay0 + ah - 60
    svg.append(f'<rect x="{leg_x}" y="{leg_y}" width="318" height="52" fill="#FFFFFF" fill-opacity="0.96" stroke="{AX_COL}" stroke-width="0.7"/>')
    for i, (_, short, col, sw, dash, shp) in enumerate(series):
        xx, yy = leg_x + 12 + (i // 2) * 160, leg_y + 19 + (i % 2) * 21
        d_attr = f' stroke-dasharray="{dash}"' if dash else ""
        svg.append(f'<line x1="{xx}" y1="{yy-3.5}" x2="{xx+18}" y2="{yy-3.5}" stroke="{col}" stroke-width="{sw}"{d_attr}/>')
        marker(xx + 9, yy - 3.5, shp, col)
        svg.append(f'<text x="{xx+24}" y="{yy}" font-family="{FONT}" font-size="10.2" fill="{AX_COL}">{esc(short)}</text>')
    svg.append(f'<text x="{ax0+12}" y="{ay0+14}" font-family="{FONT}" font-size="10" fill="#444444">Error bars: ± sd over 3 training seeds</text>')
    svg.append(f'<text x="{ax0+aw/2:.1f}" y="{ay0+ah+40}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{AX_COL}">Training Data Fraction (log scale)</text>')
    svg.append(f'<text x="20" y="{ay0+ah/2:.1f}" text-anchor="middle" font-family="{FONT}" font-size="12" fill="{AX_COL}" transform="rotate(-90 20 {ay0+ah/2:.1f})">Test Pooled Dice (tuned cutoff)</text>')
    svg.append("</svg>")
    save_svg_png(svg, "fig4_label_efficiency", out_dir)


# ----------------------------------------------------------------------------- Fig 5
def png_bytes(rgb):
    """(h, w, 3) uint8 -> PNG file bytes."""
    h, w, _ = rgb.shape

    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))
    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b"")


def false_color(img, dim=1.0):
    """SWIR1-NIR-Red composite of a (7, H, W) HLS tile; nodata dark grey."""
    lo, hi = np.array([400.0, 800.0, 150.0]), np.array([3600.0, 4800.0, 2000.0])
    bands = img[[4, 3, 2]].astype(np.float64)
    x = np.clip((bands - lo[:, None, None]) / (hi - lo)[:, None, None], 0, 1) ** 0.85 * dim * 255
    rgb = x.astype(np.uint8).transpose(1, 2, 0)
    rgb[(img[[4, 3, 2]] <= -9999).any(0)] = (24, 24, 28)
    return rgb


def seed0_preds(display_name, tiles):
    rd = [d for d in run_dirs(display_name) if d.rstrip("/").endswith("seed-0")][0]
    cutoff = json.load(open(os.path.join(rd, "cutoff.json")))["threshold"]
    z = np.load(os.path.join(rd, "score_maps_testing.npz"))
    pos = {t: i for i, t in enumerate(z["tiles"])}
    scores = z["scores"]
    return {t: np.nan_to_num(scores[pos[t]].astype(np.float32), nan=-np.inf) >= cutoff for t in tiles}


def make_fig5(out_dir):
    t = test_tiles()
    wanted = [tile for _, tiles, _ in GALLERY for tile in tiles]
    samples = {s["sample_id"]: s for s in get_samples("testing", P.SPLIT_SCHEME, 1.0) if s["sample_id"] in wanted}
    models = [(PN, "Prithvi-300M"), (UTAE, "U-TAE"), (SCR, "Prithvi-300M (scratch)")]
    preds = {m: seed0_preds(m, wanted) for m, _ in models}

    x_start, sz, gap, row_h, cat_hdr_h, cat_sep_pad = 178, 126, 8, 134, 26, 14
    W = x_start + 5 * sz + 4 * gap + 18
    H = 58 + len(GALLERY) * (cat_hdr_h + 3 * row_h) + (len(GALLERY) - 1) * cat_sep_pad + 14
    svg = svg_open(W, H, xlink=True)
    lx = 278
    for lbl, col in [("True Positive", "#009E73"), ("False Positive", "#D55E00"), ("False Negative", "#F0E442")]:
        svg.append(f'<rect x="{lx}" y="11" width="11" height="11" fill="{col}" stroke="#111111" stroke-width="0.6"/>')
        svg.append(f'<text x="{lx+16}" y="20.5" font-family="{FONT}" font-size="11" fill="#111111">{lbl}</text>')
        lx += 116
    for ci, cname in enumerate(["Before (SWIR-NIR-R)", "After (SWIR-NIR-R)"] + [s for _, s in models]):
        cx = x_start + ci * (sz + gap) + sz / 2
        svg.append(f'<text x="{cx:.1f}" y="44" text-anchor="middle" font-family="{FONT}" font-size="11.2" font-weight="bold" fill="#111111">{esc(cname)}</text>')
    y_cur = 56
    for gi, (cat_name, tiles, kind) in enumerate(GALLERY):
        if gi > 0:
            svg.append(f'<line x1="16" y1="{y_cur+4}" x2="{W-18}" y2="{y_cur+4}" stroke="#111111" stroke-width="1.3"/>')
            y_cur += cat_sep_pad
        svg.append(f'<text x="16" y="{y_cur+17}" font-family="{FONT}" font-size="12" font-weight="bold" fill="#111111">{esc(cat_name)}</text>')
        y_cur += cat_hdr_h
        for ri, tid in enumerate(tiles):
            ry = y_cur + ri * row_h
            a = t.loc[tid]
            sub1 = f"R{a.region} · {REGION_SHORT[a.region]}"
            if kind == "cloud":
                sub2 = f"{a.cloud_mean:.0%} cloud ({a.cloud_after:.0%} after)"
            else:
                brown = "n/a" if pd.isna(a["browning_share_gt_0.1"]) else f"{a['browning_share_gt_0.1']:.0%}"
                sub2 = f"{brown} browned · {a.cloud_mean:.0%} cloud"
            svg.append(f'<text x="16" y="{ry+48}" font-family="{FONT}" font-size="10.8" font-weight="bold" fill="#111111">{tid}</text>')
            svg.append(f'<text x="16" y="{ry+64}" font-family="{FONT}" font-size="9.8" fill="#444444">{esc(sub1)}</text>')
            svg.append(f'<text x="16" y="{ry+79}" font-family="{FONT}" font-size="9.3" fill="#666666">{esc(sub2)}</text>')
            s = samples[tid]
            before, after = read_hls(s["hls_paths"][0]), read_hls(s["hls_paths"][-1])
            gt = load_label(s["label_path"], P.MIN_CC_SIZE)  # 1 loss, 0 no loss, -1 ignored (< MIN_CC_SIZE px)
            panels, badges = [false_color(before), false_color(after)], [None, None]
            dim = false_color(after, 0.45)
            for m, _ in models:
                p = preds[m][tid]
                ov = dim.copy()
                tp, fp, fn = (p & (gt == 1)), (p & (gt == 0)), (~p & (gt == 1))
                ov[tp], ov[fp], ov[fn] = (0, 158, 115), (213, 94, 0), (240, 228, 66)
                d = 2 * tp.sum() / max(2 * tp.sum() + fp.sum() + fn.sum(), 1)
                panels.append(ov)
                badges.append(f"Dice {d:.2f}")
            for ci, (rgb, badge) in enumerate(zip(panels, badges)):
                px = x_start + ci * (sz + gap)
                b64 = base64.b64encode(png_bytes(rgb)).decode("ascii")
                svg.append(f'<image x="{px}" y="{ry}" width="{sz}" height="{sz}" xlink:href="data:image/png;base64,{b64}"/>')
                svg.append(f'<rect x="{px}" y="{ry}" width="{sz}" height="{sz}" fill="none" stroke="#111111" stroke-width="0.85"/>')
                if badge:
                    svg.append(f'<rect x="{px+3}" y="{ry+3}" width="54" height="15" fill="#FFFFFF" fill-opacity="0.88" stroke="#111111" stroke-width="0.6"/>')
                    svg.append(f'<text x="{px+30}" y="{ry+13.5}" text-anchor="middle" font-family="{FONT}" font-size="9.2" font-weight="bold" fill="#111111">{badge}</text>')
                if gi == 0 and ri == 0 and ci == 0:  # 2 km scale bar (67 px of 224 at 30 m -> 37.7 of 126)
                    svg.append(f'<rect x="{px+4}" y="{ry+sz-25}" width="46" height="20" fill="#FFFFFF" fill-opacity="0.88" stroke="#111111" stroke-width="0.6"/>')
                    svg.append(f'<rect x="{px+8}" y="{ry+sz-11}" width="38" height="3" fill="#111111"/>')
                    svg.append(f'<text x="{px+27}" y="{ry+sz-14.5}" text-anchor="middle" font-family="{FONT}" font-size="8.6" font-weight="bold" fill="#111111">2 km</text>')
        y_cur += 3 * row_h
    svg.append("</svg>")
    save_svg_png(svg, "fig5_qualitative_gallery", out_dir, scale=2.0)


# ----------------------------------------------------------------------------- area-matched cutoff
def area_matched():
    """Per run: validation cutoff where predicted loss area = reference area; area ratio and Dice on test."""
    rows = []
    for display in SEL.index:
        for rd in run_dirs(display):
            res = {}
            for split in ("validation", "testing"):
                z = np.load(os.path.join(rd, f"scores_{split}.npz"))
                res[split] = (z["hist"].astype(np.int64).sum(0), z["totals"].sum(0))
            (h, tot), (ht, tott) = res["validation"], res["testing"]
            k = int(np.argmin(np.abs(h.sum(0)[::-1].cumsum()[::-1] - tot[1])))
            fp, tp = ht[:, k:].sum(1)
            rows.append({"model": display, "run": os.path.relpath(rd, paths.REPO_ROOT),
                         "area_ratio_test": (tp + fp) / tott[1], "dice_test": 2 * tp / (tp + fp + tott[1])})
    df = pd.DataFrame(rows)
    out = df.groupby("model", sort=False).agg(seeds=("run", "size"), area_ratio=("area_ratio_test", "mean"),
                                              area_ratio_sd=("area_ratio_test", "std"),
                                              dice=("dice_test", "mean"), dice_sd=("dice_test", "std")).reset_index()
    path = os.path.join(paths.tables_dir(P.SPLIT_SCHEME, 1.0), "analysis_area_matched.csv")
    out.to_csv(path, index=False)
    print(out.round(3).to_string(index=False))
    print("wrote", os.path.relpath(path, paths.REPO_ROOT))


STEPS = {"fig1": make_fig1, "fig2": make_fig2, "fig3": make_fig3, "fig4": make_fig4, "fig5": make_fig5,
         "area": None}


def main():
    global SEL
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--only", nargs="+", choices=list(STEPS), default=list(STEPS))
    p.add_argument("--out", default=os.path.join(paths.REPO_ROOT, "docs", "results", "v3_2026-12-07"))
    args = p.parse_args()
    SEL = table("selection.csv").set_index("display_name")
    for step in args.only:
        if step == "area":
            area_matched()
        else:
            STEPS[step](args.out)


if __name__ == "__main__":
    main()
