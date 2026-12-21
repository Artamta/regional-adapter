# Regional adapter

Corrects FuXi-S2S subseasonal forecasts (weeks 1-6) over India for rainfall (`tp`) and
2 m temperature (`t2m`), using all 51 ensemble members.

```
FuXi ensemble mean ──> rolling experts ───────────────────┐
                       (debias, lagged, persistence,
                        each at several smoothings)        ├─> weighted mix + residual = centre
FuXi fields, recent weather ──> U-Net + transformer ──────┤
                       or neural operator                 └─> spread factor (training only)
forecast = centre, rescaled on finished forecasts
members  = forecast + its own past errors in the same season, from years FuXi never saw
```

![The whole method](figures/meeting/architecture.png)
![Inside the networks](figures/meeting/network.png)

## Files

| File | What it does |
|---|---|
| `config.yaml` | every path and setting |
| `experiments.yaml` | the ablations, as short lists of changed settings |
| `data.py` | raw files -> cache -> model-ready arrays, splits |
| `experts.py` | rolling corrections (Debias, lagged average, Persistence, climatology); smoothing; skill matching |
| `model.py` | the network: `unet`, `fno` (neural operator), `vit`, `cnn`, `mlp` or `global` |
| `modes.py` | ENSO, Indian Ocean Dipole, MJO and BSISO as known on the start date (an ablation) |
| `calibrate.py` | averages runs, rescales the anomalies, makes the members from past errors |
| `train.py` | training, yearly updates, forecasts; writes `runs/<name>/` |
| `evaluate.py` | scores against raw FuXi, the experts and ABC; confidence intervals |
| `extremes.py` | probabilities of heavy-rain, dry, hot and cold weeks |
| `leak.py` | calibration on years FuXi has seen against years it has not |
| `plots.py` | every figure in `figures/` |
| `tests.py` | no future leak, lead alignment, agreement with the stored ABC truth, CRPS, splits |

## Use

```bash
python data.py                                   # once, about 2 minutes, 9 GB
python tests.py
python train.py name=my_run model.width=32       # override any setting of config.yaml
python train.py experiments.yaml architecture    # a group of experiments
python evaluate.py                               # all runs in one table -> results_dev.md
python calibrate.py runs/a+runs/b --name both    # average two runs and calibrate
python evaluate.py runs/both --split dev         # with intervals; --split test for the final model only
```

`runs/<name>/` holds `config.yaml`, `log.csv`, `loss.png` and `scores_*.csv`; `model.pt` and
`prediction.npz` stay out of git. Prepared arrays are saved as `data/prepared-*.pt` (about 7 GB for each
data setting, more for daily input); delete them freely, they are rebuilt in about 40 seconds.
Needs torch, scipy, xarray, zarr 3, netCDF4, pandas, pyyaml, matplotlib.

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

Reference: **ABC_strong**, which is ABC (Mouatadid et al. 2023) lightly smoothed, rescaled and with its own
past errors as members (`evaluate.strong_abc`). ABC as published is too close to climatology in weeks 1-2,
which made earlier versions of this model look better than they were.

Final model: the average of `final_unet` and `final_fno` (five networks each), rescaled, with its own past
errors as members. The recipe was chosen on the development years, retrained with new seeds, frozen in a
commit and then scored once on 2019-2021. Gain over ABC_strong, 95% intervals, bold: excludes zero.

| | tp W1-2 | tp W3-6 | t2m W1-2 | t2m W3-6 |
|---|---|---|---|---|
| RMSE %, development | **+1.5** [0.8, 2.1] | **+0.6** [0.0, 1.2] | **+7.8** [5.7, 10.0] | **+4.1** [2.4, 5.9] |
| RMSE %, **test** | +0.6 [-0.2, 1.3] | +0.1 [-0.4, 0.6] | +2.0 [-0.7, 4.7] | +1.6 [-0.7, 3.9] |
| ACC x100, development | **+1.3** [0.7, 1.9] | **+5.0** [2.9, 7.4] | **+2.8** [2.0, 3.5] | **+7.1** [4.0, 10.4] |
| ACC x100, **test** | -0.1 [-1.3, 1.1] | -0.9 [-4.3, 2.4] | +1.1 [-0.3, 2.4] | -0.8 [-5.0, 3.3] |
| CRPS %, development | +0.9 [0.0, 1.7] | 0.0 [-0.9, 0.7] | **+8.3** [5.9, 10.8] | **+4.8** [2.8, 6.8] |
| CRPS %, **test** | -0.5 [-2.0, 0.6] | **-1.0** [-1.9, -0.2] | +2.2 [-1.0, 5.4] | +2.0 [-0.7, 4.8] |

1. **The gain over ABC did not hold up on the test years.** RMSE is slightly better everywhere, but no
   difference is clear, ACC is a tie, and the rain CRPS in weeks 3-6 is slightly worse. Many variants were
   compared on the same five development years, and new seeds do not protect against that.
2. **Calibrate only on years the AI model has never seen.** This does hold on the test years. FuXi was trained
   up to 2016, and its errors there are too small. Members made from the errors of 2017-18 instead of 2015-16
   improve the CRPS of our model by 1.9% (rain) and 3.6% (temperature) in weeks 1-2, and by 1.3% for
   temperature in weeks 3-6. Climatology, which does not use FuXi, gains nothing. Rain in weeks 3-6 shows no
   effect on test. Tables: `python leak.py`, [results_leak_test.md](results_leak_test.md).
3. **The leaked years are still fine for learning the mean.** Leaving them out, or matching their skill to
   that of unseen years, did not clearly improve the RMSE once the spread was calibrated.
4. **What helped on the development years:** light smoothing of the experts, which correct every cell on its
   own (up to 6.7% in week-1 temperature); an ACC term in the loss; the neural operator, only together with these.
5. **What did not:** winds and quantities derived from them, daily input, correcting every member
   separately, a bigger network, moving the maps (it only learned to smooth), global predictors from
   observations since 1979, and the climate modes as input. Seeing the MJO lowers the week-1 RMSE by 1.3% (rain) and
   1.9% (temperature), but the MJO of 7 years earlier does the same. ENSO clearly beats its control in week 1 in only one of
   two trainings. The dipole and BSISO have no such control; nothing helps rain from week 2 on.

Full tables: [development](results_dev.md), [test](results_test.md). In these, gains are against ABC as published.

## Extreme weeks

`python extremes.py runs/final_unet+runs/final_fno --name final` gives the probability of a week beyond the
10th or 90th percentile of 2002-2016 at the same cell and time of the year. It averages the share of calibrated
members beyond the limit and a small CNN trained on the events. Gain in Brier score over ABC_strong in %:

| | W1-2 development | W1-2 **test** | W3-6 development | W3-6 **test** |
|---|---|---|---|---|
| Hot | **+10.4** | **+6.5** [0.6, 11.0] | **+5.9** | **+5.3** [0.1, 9.4] |
| Cold | **+2.7** | +1.9 [-1.9, 6.3] | **+3.4** | **+2.5** [0.5, 5.4] |
| Dry | +1.3 | -1.1 [-3.8, 1.2] | **+1.1** | +0.7 [-0.1, 1.3] |
| Heavy rain | **+1.2** | +0.5 [-0.1, 1.2] | +0.1 | -0.1 [-0.5, 0.4] |

Extremes are rare and the start dates overlap: the 509 development starts hold only about 50 to 200
independent events of each kind. The development gains come after about 80 variants.

## Figures

The final model on the test years 2019-2021, from `python figures/meeting/draw.py` (diagrams: `architecture.py`).
All of them are in `figures/meeting/`; the numbers of the first are in `scores_by_week.csv` there.
`python figures/meeting/single.py` draws about 100 more, one panel each (regions, ten cities, single years, cases), in `figures/single/`.
`observations.py` there scores the rain against IMERG and IMD gauges, `spatial.py` draws IMD-style state maps and maps of skill. `inputs.py` compares input boxes and input variables, `climate_modes.py` tests ENSO, dipole, MJO and BSISO, `gifs.py` animates forecasts and BSISO.

![ACC, RMSE and bias by week](figures/meeting/scores_by_week.png)
Wet and dry spells of the monsoon. The timing comes from FuXi, the correction fixes the level:
![Monsoon spells](figures/meeting/monsoon_spells.png)
Case studies, chosen from the observations only: the driest and hottest week, and one that every method missed.
Also there: the wettest week and the coldest winter week.
![Driest monsoon week](figures/meeting/case_dry.png)
![Hottest week](figures/meeting/case_hot.png)
![Coldest week, missed](figures/meeting/case_missed.png)

### Earlier model

**The figures below still show the earlier model `updated_x5` against ABC as published**, not the final model.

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

- The test years have now been used for four models. Do not tune on them.
- 2025-2026 is not untouched: early model choices still included those years. Only starts from October 2026
  on are new.
- The intervals resample blocks of start dates within the scored years. They do not include the
  difference between years, so they are too narrow for a statement about future years.
- Most ablations are one seed; differences below about 0.5 points mean nothing. Week 1 is noisier: two trainings
  of one setting differ by up to 3.4% in RMSE, and extra inputs without information can "gain" almost 2%.
- Skill matching takes 12 numbers from the validation years, so validation scores favour it.
- `debias` and `persistence` are compact versions of Debias++ and Persistence++, not the tuned originals.
- The 2022-2026 forecasts were run locally. Three official start dates run again this way agree with the
  official files within sampling noise; differences below about 0.3 K or 0.7 mm/day in weeks 3-6 cannot be excluded.
- `acc` uses anomalies from the previous 20 years, so it is lower than in the ABC tables of the
  baseline repository, which use 1981-2010.
