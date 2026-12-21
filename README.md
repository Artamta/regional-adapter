# Regional adapter

Corrects FuXi-S2S subseasonal forecasts (weeks 1-6) over India for rainfall (`tp`) and
2 m temperature (`t2m`), using all 51 ensemble members.

```
FuXi ensemble mean ──> rolling experts ───────────────────┐
                       (debias, lagged, persistence)      ├─> weighted mix + residual = centre
FuXi fields, recent weather ──> U-Net + transformer ──────┤
                                                          └─> spread factor
corrected member = centre + spread factor x (FuXi member - FuXi mean)
```

## Files

| File | What it does |
|---|---|
| `config.yaml` | every path and setting |
| `experiments.yaml` | the ablations, as short lists of changed settings |
| `data.py` | raw files -> cache -> model-ready arrays, splits |
| `experts.py` | rolling corrections (Debias, lagged average, Persistence, climatology); skill matching |
| `model.py` | the network: `unet`, `vit`, `cnn`, `mlp` or `global` |
| `train.py` | training, yearly updates, forecasts; writes `runs/<name>/` |
| `evaluate.py` | scores against raw FuXi, the experts and ABC; confidence intervals |
| `extremes.py` | probabilities of heavy-rain, dry, hot and cold weeks |
| `plots.py` | every figure in `figures/` |
| `tests.py` | no future leak, lead alignment, agreement with the stored ABC truth, CRPS, splits |

## Use

```bash
python data.py                                   # once, about 2 minutes, 9 GB
python tests.py
python train.py name=my_run model.width=32       # override any setting of config.yaml
python train.py experiments.yaml architecture    # a group of experiments
python evaluate.py                               # all runs in one table -> results_dev.md
python evaluate.py runs/my_run --split test      # final model only
```

`runs/<name>/` holds `config.yaml`, `log.csv`, `loss.png` and `scores_*.csv`; `model.pt` and
`prediction.npz` stay out of git. Prepared arrays are saved as `data/prepared-*.pt` (about 7 GB for each
data setting, more for daily input); delete them freely, they are rebuilt in about 40 seconds.
Needs torch, xarray, zarr 3, netCDF4, pandas, pyyaml, matplotlib.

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
Splits: train 2002-2016, validation 2017-2018, recent 2022-2024, test 2019-2021, final 2025-2026.
Model choices use the development years, validation + recent. The final years are opened once.

## Results

Final model: `updated_x5`, five averaged networks that are updated every January on the finished
years since 2017. It was the best of 31 runs on the development years, which then still included
2025-2026. Gain over ABC (Mouatadid
et al. 2023), same dates and cells, positive is better:

| | tp W1-2 | tp W3-6 | t2m W1-2 | t2m W3-6 |
|---|---|---|---|---|
| RMSE, development years | +4.1% | +0.3% | +12.1% | +4.7% |
| **RMSE, test 2019-2021** | **+3.2%** | -0.3% | **+6.3%** | -0.6% |
| 95% interval, test | 2.5 to 4.0 | -0.7 to 0.1 | 3.6 to 8.9 | -3.8 to 2.6 |
| CRPS, test | +12.2% | +0.6% | +12.9% | +1.3% |
| CRPS of ABC with a tuned spread, test | +12.4% | +1.7% | +16.9% | +1.6% |

Full tables: [development](results_dev.md), [test](results_test.md).

1. **On test the gain over ABC is almost all week 1** (rain +7%, temperature +13%). Weeks 2-5 are
   ties and rain in week 6 is slightly worse, so part of the development gain did not carry over.
   The Persistence++ expert alone does as well on test.
2. **CRPS is not a win yet.** ABC with one tuned spread factor per week is as good or better.
3. **Temperature is about 0.26 K too warm on test**, more than the experts it starts from. The
   network seems to learn a constant offset from the few years after 2016.
4. **Architecture hardly matters** (development years): U-Net, ViT, CNN, depth and width are
   within about 1 point. Daily input and correcting every member separately do not help.
5. **What helps:** starting from the experts instead of raw FuXi (7 points), skill matching (1 point),
   the lagged average at weeks 3-6, and MSE for the mean with CRPS for the spread.
6. **FuXi is unrealistically good in its own training years.** Week-2 rain skill of debiased FuXi over
   climatology is 0.62 in 2012-2016 and 0.20 in 2017-2021. `experts.match_skill` corrects for it.

## Extreme weeks

`python extremes.py runs/updated_x5` gives the probability of a week beyond the 10th or 90th percentile of
2002-2016 at the same cell and time of the year. It averages two forecasts: the share of calibrated
members beyond the limit, and a small CNN trained on the events. Gain in Brier score over ABC with its own
past errors, development years only, 95% intervals:

| | weeks 1-2 | years won | weeks 3-6 | years won |
|---|---|---|---|---|
| Hot | +21.7% [18.5, 24.5] | 5/5 | +6.6% [4.7, 8.2] | 5/5 |
| Cold | +8.0% [3.7, 13.0] | 5/5 | +3.8% [1.8, 6.2] | 5/5 |
| Dry | +6.9% [3.7, 9.2] | 4/5 | +0.8% [-0.1, 1.6] | 4/5 |
| Heavy rain | +4.4% [3.3, 5.6] | 5/5 | +0.2% [-0.3, 0.7] | 2/5 |

The 509 start dates overlap: for hot weeks they hold only about 50 independent cases, for the other
events 100-200. This version was chosen among about 80 variants on the same years, so expect somewhat
less on new years. Not yet scored on the test years.

## Figures

    python plots.py runs/updated_x5 --split test                     # all figures, about a minute
    python plots.py runs/updated_x5 --split test --only bias_maps    # one figure, a few seconds

The numbers are kept in `data/figures-<run>-<split>.npz` (`--recompute` renews them). Every figure
is a PDF for the paper, without a title, and a PNG. Below: `updated_x5` on the test years 2019-2021.
Intervals are 95%, from a paired bootstrap over blocks of 13 start dates.

RMSE gain over ABC, for our model and for the simple expert it starts from:
![Gain over ABC by lead week](figures/gain_by_week.png)
Skill over climatology and anomaly correlation:
![Skill by lead week](figures/skill_by_week.png)
Mean error of the forecasts (the grid has no cells on the islands):
![Bias maps](figures/bias_maps.png)
Where we gain and lose against ABC. Each cell is tested on its own, so some dots are chance:
![Gain maps](figures/gain_maps.png)
A typical monsoon forecast, chosen by rule and not by eye:
![Example forecast](figures/example_rain.png)
All-India mean of every forecast in the test years:
![Time series](figures/time_series.png)
Spread of the members against the error, and the rank of ERA5 among the members:
![Ensemble reliability](figures/ensemble.png)
FuXi is far better on the years it was trained on, which is why we match its skill:
![FuXi skill by year](figures/training_year_skill.png)
What each part of the model adds, on the development years:
![Ablations](figures/ablations.png)

## Caveats

- The test years have now been used for three models. Do not tune on them.
- Most ablations are one seed; differences below about 0.5 points mean nothing.
- Skill matching takes 12 numbers from the validation years, so validation scores favour it.
- `debias` and `persistence` are compact versions of Debias++ and Persistence++, not the tuned originals.
- The 2022-2026 forecasts come from a different build of FuXi. That it equals the official one
  has not been shown.
- `acc` uses anomalies from the previous 20 years, so it is lower than in the ABC tables of the
  baseline repository, which use 1981-2010.
