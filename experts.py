"""Rolling statistical corrections of the FuXi ensemble mean.

These are compact versions of the three parts of Adaptive Bias Correction
(Mouatadid et al. 2023). They have no trained weights: for every start date they
are refitted on the cases that were already observed on that date.

    climatology   mean of the last `clim_years` years around the target date
    debias        FuXi + its mean past error at this lead and time of year   (Debias++)
    lagged        the same for FuXi averaged over the starts of the last `lag_days` days
    persistence   regression on debias and the last two observed weeks      (Persistence++)

Shapes:  N start dates, S lead steps, V target variables, H x W grid.
Step s covers the days  init + s*step_days + 1  ...  init + (s+1)*step_days.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

DAY = np.timedelta64(1, "D")


def day_index(dates, time):
    """Position of each date in the daily record `time`."""
    return ((dates - time[0]) / DAY).astype(int)


def daily_climatology(truth, years, margin):
    """Climatology of every day from the `years` years before it. [T, V, H, W]"""
    total = np.cumsum(np.concatenate([np.zeros_like(truth[:1]), truth], dtype=np.float64), axis=0)
    width = 2 * margin + 1
    smooth = np.full(truth.shape, np.nan, np.float32)
    smooth[margin : len(truth) - margin] = (total[width:] - total[:-width]) / width

    result = np.full(truth.shape, np.nan, np.float32)
    first = round(365.25 * years) + margin
    day = np.arange(first, len(truth))
    result[first:] = np.mean([smooth[day - round(365.25 * k)] for k in range(1, years + 1)], axis=0)
    return result


def step_means(daily, start, steps, step_days):
    """Mean over each lead step; NaN where the record has ended. [N, S, V, H, W]"""
    missing = np.full((steps * step_days + 1, *daily.shape[1:]), np.nan, np.float32)
    daily = np.concatenate([daily, missing])
    days = start[:, None, None] + 1 + np.arange(steps * step_days).reshape(steps, step_days)
    return np.stack([daily[days[:, s]].mean(axis=1) for s in range(steps)], axis=1)


def debias(raw, truth, init, step_days, years, margin, shrink):
    """FuXi plus its mean past error over similar, already observed cases."""
    result = raw.copy()
    n = len(raw)
    for s in range(raw.shape[1]):
        end = init + (s + 1) * step_days * DAY
        age = (init[:, None] - init[None, :]) / DAY           # days between start dates
        season = np.abs((age + 182.625) % 365.25 - 182.625)   # distance in time of year
        past = (end[None, :] <= init[:, None]) & (season <= margin) & (age <= years * 365.25)
        past = torch.from_numpy(past.astype(np.float32))
        error = torch.from_numpy(np.nan_to_num(truth[:, s] - raw[:, s]).reshape(n, -1))
        mean_error = past @ error / (past.sum(dim=1, keepdim=True) + shrink)
        result[:, s] += mean_error.numpy().reshape(raw[:, s].shape)
    return result


def lagged_mean(daily, init, step_days, lag_days):
    """Average of all FuXi starts of the last `lag_days` days that cover the same target days.

    daily: [N, 42, V, H, W].  Returns [N, S, V, H, W]."""
    leads = daily.shape[1]
    total = np.concatenate([np.zeros_like(daily[:, :1]), np.cumsum(daily, axis=1, dtype=np.float32)], axis=1)
    first = np.arange(0, leads, step_days)
    result = (total[:, first + step_days] - total[:, first]) / step_days
    count = np.ones((len(daily), len(first)), np.float32)
    for back in range(1, lag_days // 3 + 1):                  # starts are 3 or 4 days apart
        for i in range(back, len(daily)):
            gap = int((init[i] - init[i - back]) / DAY)
            if gap > lag_days:
                continue
            use = first[first + step_days + gap <= leads]
            result[i, : len(use)] += (total[i - back, use + gap + step_days] - total[i - back, use + gap]) / step_days
            count[i, : len(use)] += 1
    return result / count[:, :, None, None, None]


def persistence(forecast, truth, clim, recent, scale, init, step_days, ridge):
    """Per-cell ridge regression of the observed anomaly, refitted for every start date.

    Predictors: forecast anomaly, observed anomaly of the last two weeks, constant.
    recent: [N, 2, V, H, W],  scale: [1, V, 1, 1]
    """
    result = np.empty_like(clim)
    for s in range(clim.shape[1]):
        x = [(forecast[:, s] - clim[:, s]) / scale, recent[:, 0] / scale, recent[:, 1] / scale]
        x = torch.from_numpy(np.stack([*x, np.ones_like(x[0])], axis=-1)).double()
        y = torch.from_numpy(np.nan_to_num((truth[:, s] - clim[:, s]) / scale)).double()

        # Running sums over cases; row i holds the first i cases.
        xx = torch.cumsum(x[..., :, None] * x[..., None, :], dim=0)
        xy = torch.cumsum(x * y[..., None], dim=0)
        xx = torch.cat([torch.zeros_like(xx[:1]), xx])
        xy = torch.cat([torch.zeros_like(xy[:1]), xy])

        end = init + (s + 1) * step_days * DAY
        observed = np.searchsorted(end, init, side="right")   # cases finished at each start date
        weights = torch.linalg.solve(xx[observed] + ridge * torch.eye(x.shape[-1]), xy[observed])
        result[:, s] = clim[:, s] + (weights * x).sum(dim=-1).numpy() * scale
    return result


def observations(truth_daily, time, init, steps, step_days, cfg):
    """Everything the experts need to know about the observed weather.

    truth, clim   [N, S, V, H, W]  observed value and climatology of each lead step
    recent        [N, 2, V, H, W]  observed anomalies of the last two weeks
    scale         [1, V, 1, 1]     typical anomaly, from the days before the first start date
    """
    start = day_index(init, time)
    clim_daily = daily_climatology(truth_daily, cfg["clim_years"], cfg["clim_margin"])
    truth = step_means(truth_daily, start, steps, step_days)
    clim = step_means(extend_climatology(clim_daily, steps * step_days), start, steps, step_days)

    anomaly = truth_daily - clim_daily
    last_week = np.stack([anomaly[i - 6 : i + 1].mean(axis=0) for i in start])
    week_before = np.stack([anomaly[i - 13 : i - 6].mean(axis=0) for i in start])
    recent = np.stack([last_week, week_before], axis=1)
    scale = np.nanstd(anomaly[: start[0]], axis=(0, 2, 3)).reshape(1, -1, 1, 1)
    return truth, clim, recent, scale


def compute_experts(raw_daily, truth, clim, recent, scale, init, step_days, cfg):
    """All corrected forecasts, as a dict of [N, S, V, H, W] arrays. raw_daily: [N, 42, V, H, W]"""
    options = init, step_days, cfg["debias_years"], cfg["debias_margin"], cfg["shrink"]
    raw = raw_daily.reshape(len(init), -1, step_days, *raw_daily.shape[2:]).mean(axis=2)
    debiased = debias(raw, truth, *options)
    lagged = debias(lagged_mean(raw_daily, init, step_days, cfg["lag_days"]), truth, *options)
    regressed = persistence(debiased, truth, clim, recent, scale, init, step_days, cfg["ridge"])
    return {"raw": raw, "debias": debiased, "lagged": lagged, "persistence": regressed, "climatology": clim}


def match_skill(raw, truth, clim, init, seen_until, reference, weights, noise=True):
    """Make FuXi's training years as skilful as years it has never seen.

    FuXi was trained on ERA5 up to `seen_until`, so its forecasts for those years are
    unrealistically good. Each one is mixed with the forecast for the same calendar date
    in another seen year:

        mixed anomaly = a * own anomaly + sqrt(1 - a^2) * other year's anomaly

    This keeps FuXi's climatology, variance and spatial patterns and only removes signal.
    With noise=False the second term is left out, which only damps the forecast.
    `a` (one number per lead step and target) is the ratio of the anomaly correlation in the
    `reference` cases to that in the seen years.

    Returns the function that mixes a field [N, S, K, H, W] with factors [S, K], and a [S, V].
    """
    years = init.astype("datetime64[Y]").astype(int) + 1970
    seen = np.flatnonzero(years <= seen_until)
    dates = len(seen) // len(np.unique(years[seen]))          # the same start dates every year
    calendar = np.array([str(d)[5:10].replace("02-29", "02-28") for d in init[seen]]).reshape(-1, dates)
    if not (calendar == calendar[0]).all():
        raise ValueError("start dates differ between years")

    def correlation(index):
        f, t = raw[index] - clim[index], truth[index] - clim[index]
        f, t = f - f.mean(axis=0), t - t.mean(axis=0)
        total = lambda a: (a.mean(axis=0) * weights).sum(axis=(-2, -1))      # [S, V]
        return total(f * t) / np.sqrt(total(f**2) * total(t**2))

    a = (correlation(reference) / correlation(seen)).clip(0, 1)
    rng = np.random.default_rng(0)
    n_years = len(calendar)
    shift = rng.integers(1, n_years, size=(n_years, 1))       # never the same year
    other = ((np.arange(n_years)[:, None] + shift) % n_years) * dates + np.arange(dates)

    def mix(field, factors):
        result, a_ = field.copy(), factors[None, :, :, None, None].astype(np.float32)
        own = field[seen]
        slot = own.reshape(n_years, dates, *own.shape[1:]).mean(axis=0)[np.tile(np.arange(dates), n_years)]
        result[seen] = slot + a_ * (own - slot) + noise * np.sqrt(1 - a_**2) * (own[other.ravel()] - slot)
        return result

    return mix, a


def smooth(field, width):
    """Gaussian smoothing over the last two axes; `width` in grid cells. The experts correct every
    cell on its own, so their maps carry noise that a little smoothing removes."""
    return gaussian_filter(field, (0,) * (field.ndim - 2) + (width, width), mode="nearest") if width else field


def extend_climatology(clim_daily, days):
    """Reuse last year's climatology for target days beyond the end of the record."""
    return np.concatenate([clim_daily, clim_daily[-365 : -365 + days]])
