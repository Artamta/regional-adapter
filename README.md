# Regional adapter

Corrects FuXi-S2S subseasonal forecasts (weeks 1-6) over India for rainfall (`tp`) and
2 m temperature (`t2m`). Deterministic for now: it corrects the ensemble mean.

```
FuXi ensemble mean ──> rolling experts ──────────────┐
                       (debias, persistence, clim.)  ├─> weighted mix + residual ─> corrected forecast
FuXi fields, recent weather ──> U-Net + transformer ─┘
```

## Files

| File | What it does |
|---|---|
| `config.yaml` | every path and setting |
| `data.py` | raw files -> cache -> model-ready arrays, splits |
| `experts.py` | rolling Debias, Persistence and climatology; skill matching |
| `model.py` | U-Net with a space-time transformer in latent space |
| `train.py` | training loop; writes `runs/<name>/` |
| `evaluate.py` | scores against raw FuXi, the experts and ABC |
| `ablations.sh` | the ablation set |
| `plots.py` | every figure in `figures/` |
| `tests.py` | no future leak, lead alignment, agreement with the stored ABC truth, split overlap |

## Use

```bash
python data.py                                   # once, about 2 minutes, 5 GB
python tests.py
python train.py name=my_run model.width=32       # override any setting of config.yaml
python evaluate.py runs/my_run --split test
python evaluate.py --summary                     # all runs -> results_val.md
```

`runs/<name>/` holds `config.yaml`, `log.csv`, `loss.png`, `scores_*.csv`, and the
checkpoints `best.pt` and `last.pt` (not in git). Needs torch, xarray, zarr 3, netCDF4, pandas,
pyyaml, matplotlib.

## Data

2,575 forecasts, 51 members, 42 daily leads, 27 x 27 cells at 1.5° (0-39N, 60-99E).
Variables: tp, t2m, msl, and u, v at 850, 500 and 250 hPa.

| Start dates | Forecasts | Source |
|---|---|---|
| 2002-01-03 to 2021-12-29 | 2,080 (104 a year) | official FuXi-S2S reforecast |
| 2022-01-03 to 2026-09-29 | 495 | FuXi-S2S ONNX model run locally from ERA5 |

Raw data is reached through links in `data/source/` (not in git), so no cluster path is published:

| Link | Points to |
|---|---|
| `archive_india`, `hindcast_india` | one `YYYYMMDD.nc` per start date |
| `era5` | yearly `pr_YYYY.nc`, `tas_YYYY.nc`, 1.5° |
| `india_mask.npz` | `india_weight`, area of India in each cell |
| `india.geojson` | state borders for the maps (optional) |
| `abc_baseline` | stored ABC forecasts, `india_era5_<variable>_W<week>.npz` |

Truth: ERA5 daily, 1979 to 2026-10-08. Lead day k is the day `start + k`.
Splits: train 2002-2016, validation 2017-2018, test 2019-2021, recent 2022-2026.

## First results

RMSE gain over ABC (Mouatadid et al. 2023), same dates and cells; positive is better.
Full tables: [validation](results_val.md), [test](results_test.md), [recent](results_recent.md).

| Test 2019-2021 | tp W1-2 | tp W3-6 | t2m W1-2 | t2m W3-6 |
|---|---|---|---|---|
| raw FuXi | -6.4% | -6.7% | -62.1% | -41.4% |
| persistence expert alone | +3.1% | -0.6% | +7.9% | +0.5% |
| **default model** | +3.2% | -0.6% | +8.0% | +0.4% |
| default without skill matching | +1.3% | -0.9% | +7.2% | +0.6% |

1. **FuXi is unrealistically good in its own training years.** Skill of debiased FuXi over
   climatology (1 - MSE ratio) for week-2 rain is 0.62 in 2012-2016 and 0.20 in 2017-2021. A
   corrector trained on 2002-2016 learns to trust FuXi too much.
2. **Skill matching** (`experts.match_skill`) dilutes the training-year forecasts to the skill
   of unseen years. It helps in weeks 1-2. The larger weeks 3-6 gain seen on validation did not
   carry over to the test years.
3. **The network does not yet add skill.** The default model equals the persistence expert it
   starts from; in two of three seeds the best epoch is 0.

## Figures

Drawn by `python plots.py`. "Our model" is `runs/default`.

![Scores by lead week](figures/scores_by_week.png)
![Bias maps](figures/bias_maps.png)
![Gain over ABC](figures/gain_over_abc.png)
![Example forecast](figures/example_week2_rain.png)
![FuXi skill by year](figures/training_year_skill.png)
![Ablations](figures/ablations.png)

Skill matching uses one factor per lead week for both variables. For temperature that removes
too much signal in most training years (blue line, right panel), so a factor per variable is the
next thing to try.

## Caveats

- Skill matching takes 6 numbers from the validation years, so validation scores favour it.
- `debias` and `persistence` are compact versions of Debias++ and Persistence++, not the tuned
  originals. `old_approach` (raw FuXi + residual network) imitates earlier work, it is not a rerun.
- The 2022-2026 forecasts come from a different build of FuXi. That it equals the official one
  has not been shown.
- `acc` uses anomalies from the previous 20 years, so it is lower than in the ABC tables of the
  baseline repository, which use 1981-2010.
