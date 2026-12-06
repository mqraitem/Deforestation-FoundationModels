# Next Steps — Preparing the RSE Submission

**Date:** 2026-12-06  
**Latest test-set report:** [`results/v2_2026-12-03/summary.md`](results/v2_2026-12-03/summary.md)  
**Validation adaptation study:** [`results/prithvi_iter_2026-12-05/summary.md`](results/prithvi_iter_2026-12-05/summary.md)

---

## Goal

Move forward with **`Prithvi-300M (prinorm)`** as our Prithvi recipe and build a clean, focused experimental and analysis package for **Remote Sensing of Environment (RSE)**—emphasizing *when, where, and why* foundation models help (and where all methods struggle) rather than detailing every exploratory screen.

---

## 1. Finish the Core Test-Set Table (`v3`)

Four trained models (all 3 seeds finished) have not yet been evaluated on the `spatial_gap3_v2` test split:

1. **Run test evaluation (validation-chosen cutoff `t*` + AP + event recall)** on:
   - `prithvi_300m_prinorm` (`lr=3e-4, 25 ep`, 3 seeds)
   - `prithvi_300m_scratch` (`lr=1e-4, 100 ep`, 3 seeds)
   - `prithvi_100m_scratch` (`lr=3e-4, 100 ep`, 3 seeds)
   - `tsvit` (`lr=3e-4, 100 ep`, 3 seeds)
2. **Train and evaluate `prithvi_100m_prinorm` (3 seeds):**
   - Keeps the `100M` vs. `300M` comparison strictly fair (both using Prithvi pretraining band statistics).
   - Keep `prithvi_300m` (dataset norm) only as a short normalization ablation showing why matching pretraining statistics matters (`+0.016` val AP).

---

## 2. Core RSE Ablations (1–2 Targeted Experiments)

1. **Label-efficiency curve (`10%`, `20%`, `50%`, `100%` training data):**
   - Compare `Prithvi-300M (prinorm)` against `Prithvi-300M (scratch)`, `U-TAE`, and `LightGBM` on the same 100% validation/test splits.
   - Directly tests the strongest practical motivation for EO foundation models in RSE: performance under scarce labels.
2. **Bi-temporal (`before` + `after`) vs. 4-date (`before` + 2×`during` + `after`) *(optional, high RSE value)*:**
   - Quantifies how much the intermediate `during` observations actually add for `Prithvi-300M (prinorm)` vs. `U-TAE`, especially on cloudy chips.

---

## 3. Error Exploration & Analysis (No Retraining Required)

Run directly on the saved test predictions, score histograms, Fmask cloud arrays, and tile metadata (`split/tiles_spatial_gap3_v2.csv`):

1. **Physical & ecological stratification:**
   - **Biome / region:** Map `R0–R5` to named South American ecological zones (e.g., moist Amazon, Cerrado/Chaco dry forest, Guiana Shield, Andean foothills) and compare per-biome AP and Dice.
   - **Cloud contamination:** Stratify performance by tile Fmask cloud fraction (`0–10%`, `10–30%`, `30–50%`, `>50%`) to show how Prithvi vs. CNNs/LightGBM degrade under clouds.
   - **Seasonality:** Split by wet vs. dry season (acquisition DOY) to isolate dry-forest phenology and fire confusion.
   - **Alert confidence (`conf4_px` vs. `pos_px`):** Compare recall on confirmed (`conf4`) vs. lower-confidence alerts.
   - **Clearing size & boundary vs. object errors:** Combine `events_by_size` (`10–24` to `500+ px`) with a simple breakdown of boundary pixels (within 1–2 px of GT) vs. disjoint false alarms and missed events.
2. **Area-estimation accuracy & calibration:**
   - Scatter plot and bias/R² of **predicted vs. reference deforested area (ha)** per tile and per region, showing how validation-calibrated `t*` removes the systematic area underestimation of default `argmax`.
3. **Visual error audit (4–5 archetypal chips):**
   - Side-by-side `before / during / after` RGB & SWIR-NIR-Red false-color chips with GT and prediction overlays (`Prithvi-300M (prinorm)` vs. `U-TAE` vs. `LightGBM`):
     1. Small clearing (`10–24 px`) caught by Prithvi, missed by CNNs.
     2. Heavy-cloud sequence (`>50%` Fmask).
     3. Dry-forest / seasonal / fire-scar false positive.
     4. Apparent "false positive" where the imagery shows a real clearing missed or delayed in the alert label (qualitative check on reference-label noise).

---

## 4. Target Paper Figures (5 Figures)

1. **Fig 1 — Study area & `spatial_gap3_v2` split map:** Named biomes/regions, ≥27 km cluster buffer inset, and split balance.
2. **Fig 2 — Main benchmark & pretraining gain:** Full Precision–Recall curves (with AP and validation-tuned `t*` points) + paired cluster-bootstrap ΔDice CIs (pretrained vs. scratch vs. CNNs/LightGBM/spectral).
3. **Fig 3 — Where models win and fail:** 4-panel breakdown by clearing size, cloud cover, biome/season, and predicted-vs-reference area (ha).
4. **Fig 4 — Data efficiency & temporal context:** `10%–100%` training-data curves (+ 2-date vs. 4-date comparison if run).
5. **Fig 5 — Qualitative error gallery:** 4–5 representative chips (small clearing, cloudy chip, dry-forest FP, alert-label omission).
