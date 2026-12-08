# Audit decisions and remediation plan (2026-12-07)

Decisions on [`codebase_audit_2026-12-07.md`](codebase_audit_2026-12-07.md), taken item by item.

## Decisions

| ID | Issue | Decision |
|---|---|---|
| C1 | U-TAE output `BatchNorm2d(2) -> ReLU` (12% of loss px tied at 0) | **Fix** (plain final conv; also drop the `smart_forward` dummy pass) and **rerun U-TAE** (100% sweep + label efficiency). Methods: we removed the output activation of the reference implementation (it was designed for many-class argmax; incompatible with a 2-class, cutoff-tuned evaluation). |
| C2 | Area R² divides by the spread of predictions | **Fix** (`SST` of the reference); rerun `analysis.py`; **drop R²** from the v3 area note, keep area ratios. |
| C3 | Clusters assigned to one region in `report.py` | **Fixed by dropping the bootstrap** (see M10): per-region Dice from each tile's own region. |
| C4 | `phenology.py` sums seeds before the `>= 50` loss-px filter | **Fix**: Spearman per run (loss px >= 50, clear bg px >= 1000), mean over seeds; rerun. |
| M1 | Negative reflectances -> \|NDVI\|, \|NBR\| > 1 | **Fix** in `spectral.py` and `pixels.py` (pixel with a negative band = unscored / NaN feature); **rerun spectral baselines and LightGBM** (100% + 10/20/50%). |
| M2 | Tied `during` timestamps (579 tiles, same overpass) | **No code change** (cached sample lists are the source of truth). **Export** the cached lists (with file order) to `split/`; **document** that 10% of tiles have two `during` images from one overpass. |
| M3 | Selection at argmax, reporting at tuned cutoff | **Keep**; document the two-stage protocol in Methods. |
| M4 | `events_by_size.csv` mixes argmax (neural) and tuned (baselines) | **Regenerate at tuned cutoffs** from saved score maps (CPU). Convention: every thresholded analysis uses the validation-tuned cutoff. |
| M5 | 3D U-Net dropout on per-class logits | **Keep** (reference architecture). |
| M6 | TSViT: day-of-year only (13% of val/test tiles cross New Year); 16x16 patches | **Keep as published**; document both; add a CPU comparison of Dice on year-crossing vs other tiles, all models. |
| M7 | Label-efficiency recipe | **Replace** "equal optimizer steps" by recipe (B): at each fraction, epoch grid {10, 25, 50, 100} with the model's 100% learning rate, same two-stage selection as at 100%, warmup 1 epoch as at 100%. Rerun Prithvi-300M PN, Prithvi-300M scratch, U-TAE (after its C1 rerun) at 10/20/50%. LightGBM unchanged. Document: subsets sample tiles within training clusters (label density, not geographic coverage). |
| M8 | Ignored < 10 px clearings not in the "near" zone | **Keep** (they are treated as label noise); document near/far relative to clearings >= 10 px. |
| M9 | Equal-precision search matches empty score ranges | **Fix**: only cutoffs with predictions; "not reached" when the target precision is never achieved. |
| M10 | Bootstrap details | **Drop the bootstrap altogether**: uncertainty = mean ± std over the 3 seeds; remove CIs / p-values from `report.py` and v3. |
| M11 | (a) clouds unmasked for neural models; (b) 11 tiles without ecoregion; (c) season = after date | (a) **document**; (b) **fix** with nearest-polygon fallback; (c) **document** (37% of test tiles, 46% of loss px, span a season change). |
| M12 | (c) raw-band concatenation in the Prithvi head | **Ablate**: Prithvi-300M PN and Prithvi-300M scratch without the raw-band concat, 3 seeds at their selected settings, tuned-cutoff test Dice + clearing-size breakdown. Other M12 items: no action. |
| Minor | hygiene | **Fix** `sweep/launch.py` job names (include data fraction) and the snapshot-deletion guard (needed before relaunching); **fix** `phenology.py` tile rates on clear pixels only; **paper wording** for the split gap (3 empty cells, ~25.4 km). Ignore the rest. |

## Order

**Phase 1: code fixes (CPU, no jobs depend on these files while editing)**
1. `analysis.py` (C2), `report.py` (drop bootstrap; C3), `phenology.py` (C4, clear-pixel rates), `pr_curves.py` (M9),
   `forestloss/spectral.py` + `forestloss/pixels.py` (M1), `ecoregions.py` (M11b), `sweep/launch.py` (job names,
   snapshot guard), events-by-size at tuned cutoffs (M4), year-crossing comparison (M6), export cached sample lists (M2).
2. Model changes, additive: U-TAE output head (C1); Prithvi "no raw bands" variants (M12c).

**Phase 2: reruns**
1. CPU: `ecoregions.py`; spectral baselines; LightGBM (100% + 10/20/50%); then for the baselines `event_metrics.py`
   and `save_maps.py`.
2. GPU: U-TAE 100% sweep (stage 1 + stage 2) -> selection -> evaluation chain; raw-band ablations (PN, scratch).
3. GPU: label efficiency, recipe (B), for PN and scratch now; U-TAE once its 100% learning rate is selected.
4. CPU, after all of the above: `pr_curves.py` -> `report.py` -> `analysis.py` -> `phenology.py` (100% and each fraction).

**Phase 3: write-up**
- Update `docs/results/v3_2026-12-07/summary.md`: U-TAE numbers, area note (no R²), uncertainty = seed std only,
  label-efficiency table + Figure 4, TSViT year-crossing result, raw-band ablation; regenerate affected figures.
- Methods / limitations sentences: C1, M2, M3, M5, M6, M7 (label density), M8, M11a, M11c, split gap wording.
