# Results Archive

Versioned scientific summaries for the short-window forest-loss delineation benchmark (`deforest_bench`).

| Version | Date | Split | Scope | Report |
|---|---|---|---|---|
| `prithvi_iter_2026-12-05` | 2026-12-05 | `spatial_gap3_v2` *(val only)* | Validation-only Prithvi-300M adaptation & diagnostic study (15 variants across Track A/B + 6 `prithvi-iter` rounds: `prinorm` win, fine-tuning/LoRA/TCA/cloud/date plateau, token-zero & MAE diagnostics, completed scratch/TSViT controls) | [summary.md](prithvi_iter_2026-12-05/summary.md) |
| `v2_2026-12-03` | 2026-12-03 | `spatial_gap3_v2` | 100%-data results with validation-calibrated thresholds, cluster-bootstrapped CIs, threshold-free AP (overall & per-region), precision-matched event-size recall, LightGBM & spectral baselines, and Stage-1 scratch/TSViT preview | [summary.md](v2_2026-12-03/summary.md) |
| `v1_2026-11-30` | 2026-11-30 | `spatial_gap3_v2` | Initial ground-up benchmark overview and 100%-data default-threshold results for the first 5 completed models (`Prithvi-300M`, `Prithvi-100M`, `U-TAE`, `3D U-Net`, `2D U-Net`) | [summary.md](v1_2026-11-30/summary.md) |
