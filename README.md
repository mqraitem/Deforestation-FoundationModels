# Short-window forest-loss delineation benchmark

Do pretrained Earth-observation foundation models (Prithvi-EO V2, 100M and 300M) beat task-specific
spatio-temporal CNNs (U-TAE, 3D U-Net, 2D U-Net) at mapping recent forest loss from 4-date HLS stacks,
when tested on geographically unseen regions?

Documentation and versioned results live in [`docs/`](docs/README.md); the current report is
[`docs/results/v2_2026-12-03/summary.md`](docs/results/v2_2026-12-03/summary.md). The code below follows that
report section by section, and reproduces its tables.

## Layout

| Summary section | What | Code |
|---|---|---|
| 1. Problem & dataset | 4-date HLS chips (before / during / during / after a 30-day alert window), 6 bands, binary loss labels; components < 10 px ignored; per-band normalization with training statistics | [`forestloss/data.py`](forestloss/data.py) |
| 2. Spatial split | `spatial_gap3_v2`: whole spatial clusters assigned, validation/test ≥ 27 km from training, balanced over 6 k-means regions, no tile dropped | [`split/`](split/): `build_tile_table.py` → `tiles.csv` → `make_split.py` → `nrt_spatial_gap3_v2.json` |
| 3. Models | Prithvi-300M / 100M (pretrained), Prithvi-300M from scratch, TSViT, U-TAE, 3D U-Net, 2D U-Net | [`forestloss/models/`](forestloss/models/__init__.py) (registry) |
| 3. Non-learned and per-pixel baselines | dNBR / dNDVI drop from the before date; LightGBM on 63 per-pixel features (bands, indices, differences to before); threshold tuned on validation | [`forestloss/spectral.py`](forestloss/spectral.py), [`forestloss/pixels.py`](forestloss/pixels.py), [`forestloss/baselines.py`](forestloss/baselines.py), [`spectral_baseline.py`](spectral_baseline.py), [`lightgbm_baseline.py`](lightgbm_baseline.py) (CPU) |
| 3. Protocol | CE + 2× Dice, AdamW, grad clip 1.0, batch 16, 1 warmup epoch, LR grid {3e-3, 1e-3, 3e-4, 1e-4}, budgets {10, 25, 50, 100} via warmup-stable-decay, Prithvi backbone at LR/30, fp32 for BatchNorm models | [`forestloss/protocol.py`](forestloss/protocol.py) (all constants), [`forestloss/optim.py`](forestloss/optim.py), [`forestloss/metrics.py`](forestloss/metrics.py), [`train.py`](train.py) |
| 3. Sweep | stage 1: all (lr, budget), seed 0; stage 2: top-3 finalists, seeds 1–2; WSD branch jobs from main-run snapshots | [`sweep/launch.py`](sweep/launch.py) |
| 3. Selection | best 3-seed validation mean among the stage-1 finalists | [`select_runs.py`](select_runs.py), [`forestloss/selection.py`](forestloss/selection.py) |
| 4. Results | selected setting evaluated once on test at each seed's validation-tuned cutoff (best validation Dice; argmax kept as a secondary table); pooled and region-averaged Dice; paired cluster bootstrap; AP and event recall by clearing size | [`evaluate.py`](evaluate.py), [`event_metrics.py`](event_metrics.py) (GPU), [`pr_curves.py`](pr_curves.py), [`report.py`](report.py) |

## Setup

```bash
conda env create -f environment.yml && conda activate forestloss
```

Data locations are in [`paths.txt`](paths.txt) (relative to the repo root; environment variables of the
same names override them). By default:

```
data/NRT/hls/*.tif, data/NRT/labels/*.tif   chips and labels
data/prithvi_checkpoints/                   Prithvi_EO_V2_{100M_TL,300M}.pt
data/cache, data/checkpoints, data/wsd_snapshots, artifacts/   created by the code
```

`data/` and `artifacts/` are not tracked.

## Reproducing the results

```bash
python split/make_split.py                  # optional: regenerates split/nrt_spatial_gap3_v2.json exactly

python sweep/launch.py --stage 1            # every model x lr, seed 0, budgets 10/25/50/100
python select_runs.py                       # after stage 1: finalists per model
python sweep/launch.py --stage 2            # finalists, seeds 1 and 2
python select_runs.py                       # selected setting per model -> selection.csv
python -m sweep.cluster evaluate.py        # test, once, for the selected settings (GPU job)
python -m sweep.cluster --cpu spectral_baseline.py   # spectral baselines dNBR / dNDVI (CPU job)
python -m sweep.cluster --cpu --cpus 16 --time 12:00:00 lightgbm_baseline.py   # per-pixel LightGBM (CPU job)
python -m sweep.cluster --gpu_mem 24G event_metrics.py   # per-pixel scores and events, all selected runs (GPU job)
python pr_curves.py                         # validation-tuned cutoffs, AP, PR at matched precision
python report.py                            # report_{summary,regions,gaps}.csv at tuned cutoffs
python report.py --cutoff argmax            # ..._argmax.csv at the default threshold
```

Tables go to `artifacts/tables/<split>/datapct-<p>/`. `--models` restricts any step to some models,
`--dry_run` shows what the launcher would submit. The launcher skips finished runs and queued jobs, so it
is safe to re-run. Jobs run `sweep/job.sh`, which activates `$CONDA_ENV` (default `forestloss`, the `environment.yml` name;
export `CONDA_ENV=<name>` before launching to use another environment).

A single run, without the cluster:

```bash
python train.py --model utae --lr 1e-3 --epochs 10 --seed 0
```

Each run writes `artifacts/runs/<split>/datapct-<p>/<model>/lr-<lr>_ep-<epochs>_seed-<seed>/`
(`run.json` with the configuration and final validation metrics, `metrics.csv` per epoch, `train.log`)
and its weights to `data/checkpoints/` under the same path.

## Checks

```bash
python tests/check_core.py
```

Fast CPU checks: label handling, micro Dice, loss masking, the WSD schedule, resume from a saved state,
the selection rule, split separation, job submission, and that every model builds and runs.
