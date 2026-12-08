# Documentation

Project write-ups, versioned results, roadmaps, and design notes for `deforest_bench`.

| Document | Date | Description |
|---|---|---|
| [results/v3_2026-12-07/summary.md](results/v3_2026-12-07/summary.md) | 2026-12-07 | **Latest benchmark mini-paper (`v3`, 5 figures)** — full test results (`Prithvi-300M/100M PN`, `scratch`, `TSViT`, CNNs, `LightGBM`, spectral), `10–100%` label efficiency, biome/cloud/browning diagnostics, area accounting, and qualitative HLS gallery |
| [results/prithvi_iter_2026-12-05/summary.md](results/prithvi_iter_2026-12-05/summary.md) | 2026-12-05 | Prithvi-300M adaptation & diagnostic study (validation only) — 15 variants across Track A/B & 6 `prithvi-iter` rounds (`prinorm` win, LoRA/TCA/cloud/date plateau, token-zero & MAE ablations) |
| [results/v2_2026-12-03/summary.md](results/v2_2026-12-03/summary.md) | 2026-12-03 | Prior test-set benchmark report (`v2`, first 5 DL models + baselines; see [results/README.md](results/README.md) for earlier versions) |
| [results/v1_2026-11-30/summary.md](results/v1_2026-11-30/summary.md) | 2026-11-30 | Initial benchmark report (`spatial_gap3_v2`, 100% data, first 5 models at default threshold) |
| [next_steps_2026-12-06.md](next_steps_2026-12-06.md) | 2026-12-06 | **Current roadmap** (focused RSE submission plan: finish `v3` test eval + `100M prinorm`, data-efficiency & 2-vs-4-date ablations, cloud/biome/season/area-bias error analyses, and 5-figure blueprint) |
| [next_steps_2026-12-04.md](next_steps_2026-12-04.md) | 2026-12-04 | Dec 3–4 screen readout (`prinorm` win, scratch/TSViT controls, validation-only AP & `t*` check) |
| [next_steps_2026-12-03.md](next_steps_2026-12-03.md) | 2026-12-03 | Post-`v2` roadmap (Phase 1 closures + ranked Prithvi improvements — 2× crops, time-only `300M_TL`, pretraining norm, Focal/Dice loss, `Prithvi-MSDiff` + `Rein`/LoRA PEFT, 600M & low-data sweeps) |
| [next_steps_2026-11-30.md](next_steps_2026-11-30.md) | 2026-11-30 *(updated 2026-12-02)* | Phase 1 model lineup, completed repo fixes, and initial baseline roadmap |
| [prithvi_architectures_2026-12-02.md](prithvi_architectures_2026-12-02.md) | 2026-12-02 | Related works and candidate architectures on top of Prithvi-EO V2 (`Prithvi-MSDiff`, Prithvi-gated high-resolution spectral-difference refiner, PEFT/Rein, and 2× crop resolution) |
| [../split/balance_spatial_gap3_v2.txt](../split/balance_spatial_gap3_v2.txt) | 2026-11-27 | Regional, cluster-size, and class-balance verification table for the `spatial_gap3_v2` split |
