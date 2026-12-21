"""Rain scores against observations that are independent of ERA5: IMERG (satellite) and IMD (rain gauges).

    python figures/meeting/observations.py [folder]      a few seconds, default folder figures/single/8_imerg/

IMERG Final V07B is on a 1 degree grid, IMD on 0.25 degrees; both are averaged onto our 1.5 degree cells by
area. Anomalies of the forecasts use the ERA5 normal; those of IMERG and IMD use their own normal, without
the test years (IMERG: 2015-18 and 2022-24, about six years; IMD: 2001-18). An IMD day ends at 03 UTC, so
UTC day X is compared with IMD day X + 1.
"""

import csv
import sys
from pathlib import Path

import numpy as np
import xarray as xr

import single
from draw import BLUE, CACHE, DAY, DRY_WET, GRAY, INK, METHODS, ORANGE, WEEKS, draw_map, india_outline, plots, plt

single.OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single/8_imerg")
MEAN_RAIN = plt.get_cmap("YlGnBu")


def overlap(cells, size, grid, step):
    """Share of every 1.5 degree cell covered by each cell of a finer grid. [cell, grid]"""
    low, high = np.maximum(cells[:, None] - size / 2, grid - step / 2), np.minimum(cells[:, None] + size / 2, grid + step / 2)
    return np.clip(high - low, 0, None) / size


def imerg(d):
    rain = xr.open_dataset("data/source/imerg.nc4").precipitation.sel(lat=slice(42, -3), lon=slice(57, 102)).transpose("time", "lat", "lon")
    field = overlap(d["lat"], 1.5, rain.lat.values, 1.0) @ rain.values @ overlap(d["lon"], 1.5, rain.lon.values, 1.0).T
    return rain.time.values.astype("datetime64[D]"), field[:, d["cells"]]


def imd(d):
    lat, lon, days, fields = 6.5 + 0.25 * np.arange(129), 66.5 + 0.25 * np.arange(135), [], []
    for year in range(2001, 2023):
        rain = np.fromfile(f"data/source/imd_rain/{year}.grd", "f4").reshape(-1, len(lat), len(lon)).astype(float)
        into = lambda x: overlap(d["lat"], 1.5, lat, 0.25) @ x @ overlap(d["lon"], 1.5, lon, 0.25).T
        share = into((rain > -900) * 1.0)
        fields.append(np.where(share > 0.25, into(np.where(rain > -900, rain, 0)) / np.maximum(share, 1e-9), np.nan)[:, d["cells"]])
        days.append(np.datetime64(f"{year}-01-01") + np.arange(len(rain)) - DAY)
    return np.concatenate(days), np.concatenate(fields)


def weekly(d, days, rain, normal_years):
    """Weekly means for every test forecast and their normal (31-day window around each calendar day). [start, week, cell]"""
    daily = np.full(((days[-1] - days[0]).astype(int) + 1, rain.shape[1]), np.nan)
    daily[(days - days[0]).astype(int)] = rain
    of_year = lambda t: (t - t.astype("datetime64[Y]")).astype(int)
    use = np.isin(days.astype("datetime64[Y]").astype(int) + 1970, normal_years)
    distance = lambda k: np.abs((of_year(days[use]) - k + 183) % 366 - 183)
    normal = np.stack([rain[use][distance(k) <= 15].mean(axis=0) for k in range(366)])
    target = d["init"][:, None, None] + (1 + 7 * np.arange(6)[:, None] + np.arange(7)) * DAY               # [start, week, day]
    return daily[(target - days[0]).astype(int)].mean(axis=2), normal[of_year(target)].mean(axis=2)


def load(d):
    """{name: (weekly truth, its normal, cell weights)}"""
    result = {"ERA5": (d["truth"][:, :, 0], d["field_clim"][:, :, 0], d["weights"])}
    for name, (days, rain), years in (("IMERG", imerg(d), [2015, 2016, 2017, 2018, 2022, 2023, 2024]), ("IMD", imd(d), range(2001, 2019))):
        truth, normal = weekly(d, days, rain, years)
        good = np.isfinite(truth).all(axis=(0, 1)) & np.isfinite(normal).all(axis=(0, 1))
        weights = np.where(good, d["weights"], 0)
        assert weights.sum() > 0.98 * d["weights"].sum(), name                                              # no gaps in the test years
        result[name] = np.where(good, truth, 0), np.where(good, normal, 0), weights / weights.sum()
    return result


def scores(forecast, forecast_normal, truth, normal, weights):
    """ACC and RMSE of every forecast [start, week], and the size of the mean error at a cell [week]."""
    a, b, error = forecast - forecast_normal, truth - normal, forecast - truth
    acc = (a * b) @ weights / np.sqrt((a * a @ weights) * (b * b @ weights))
    return {"acc": acc, "rmse": np.sqrt(error**2 @ weights), "bias": np.abs(error.mean(axis=0)) @ weights}


LABELS = {"acc": ("ACC", "higher is better", ""), "rmse": ("RMSE", "lower is better", " [mm/day]"), "bias": ("Mean absolute bias", "lower is better", " [mm/day]")}


def bars(axis, table, metric, unit=None, limit=None):
    """Raw FuXi, ABC and our model side by side for every week."""
    for i, (k, colour, name) in enumerate(METHODS):
        y = np.asarray(table[k][metric])
        y = y.mean(axis=0) if y.ndim == 2 else y
        drawn = axis.bar(WEEKS + 0.31 * (i - 1), y, width=0.29, color=colour, label=name)
        axis.bar_label(drawn, [f"{value:.2f}" for value in y], padding=2, fontsize=11, color=INK, zorder=5, weight="bold" if k == "ours" else "normal")
    label, better, mm = LABELS[metric]
    if limit is not None:
        axis.axhline(limit[metric].mean(), color=INK, lw=1.8, ls=(0, (4, 3)), label="ERA5 scored against IMERG", zorder=1)
    axis.set(xlabel="Forecast week", xticks=WEEKS, ylabel=label + (mm if unit is None or not mm else f" [{unit}]"))
    axis.set_ylim(0, 1.12 * axis.dataLim.y1)
    axis.grid(axis="y")
    axis.set_title(f"{label}  ({better})", fontsize=17)


def key_plot(table, title, subtitle, name, unit=None, limit=None):
    figure, axes = plt.subplots(1, 3, figsize=(24, 7))
    figure.suptitle(f"{title}\n", x=0.01, ha="left", fontsize=24, weight="bold")
    figure.text(0.0105, 0.905, subtitle, fontsize=16, color="#46505c")
    for axis, metric in zip(axes, LABELS):
        bars(axis, table, metric, unit, limit)
    single.finish(figure, axes[1], name)                                                                    # the middle panel has every legend entry
    for metric, (label, better, _) in LABELS.items():
        figure, axis = plt.subplots(figsize=(10.5, 6))
        bars(axis, table, metric, unit, limit)
        axis.set_title(f"{title.split(',')[0]}: {label}", pad=34, fontsize=19)
        axis.text(0, 1.025, f"{subtitle.split(',')[0]}, {better}", transform=axis.transAxes, fontsize=14, color="#46505c")
        single.finish(figure, axis, f"one_panel/{name}_{metric}")


def week3(tables):
    """Week-3 rain ACC against three independent observations."""
    figure, axis = single.start("Rainfall, 3 weeks ahead: ACC against three observations", "All India, 312 forecasts in 2019-2021, lines show 95% intervals", (10.5, 6))
    for i, (k, colour, name) in enumerate(METHODS):
        value, low, high = np.transpose([plots.with_interval(lambda x: x, tables[o][k]["acc"][:, 2:3])[:, 0] for o in ("IMERG", "IMD", "ERA5")])
        axis.bar(np.arange(3) + 0.28 * (i - 1), value, width=0.26, color=colour, label=name)
        axis.errorbar(np.arange(3) + 0.28 * (i - 1), value, [value - low, high - value], fmt="none", color=INK, lw=1.3, capsize=4)
        for x, y in zip(np.arange(3) + 0.28 * (i - 1), value):
            axis.text(x, 0.012, f"{y:.2f}", ha="center", color="white", fontsize=13, weight="bold")
    axis.set_xticks(range(3), ["IMERG (satellite)", "IMD (rain gauges)", "ERA5 (reanalysis)"])
    axis.set_ylabel("ACC")
    single.finish(figure, axis, "week3_acc_three_observations")


def rain_series(d, truth, year, week):
    """IMERG, raw FuXi, ABC and our model over one monsoon."""
    x, weights = d["init"] + (7 * week + 4) * DAY, d["weights"] / d["weights"].sum()
    use = (x >= np.datetime64(f"{year}-05-15")) & (x <= np.datetime64(f"{year}-10-31"))
    lines = {k: (d[f"field_{k}"][:, week, 0] @ weights)[use] for k, _, _ in METHODS}
    observed = (truth[:, week] @ weights)[use]
    figure, axis = single.start(f"All India: weekly rainfall {year}, {single.ahead(week)}",
                                "RMSE of these weeks: " + ", ".join(f"{name} {single.rmse(lines[k], observed):.2f}" for k, _, name in METHODS) + " mm/day")
    axis.plot(x[use], observed, color=INK, lw=3.2, label="IMERG (observed)")
    for k, colour, name in METHODS:
        axis.plot(x[use], lines[k], color=colour, lw=2.2 if k != "ours" else 3, ls="--" if k == "abc" else "-", label=name)
    axis.set(ylabel="mm/day", ylim=(0, None), xlim=(x[use][0], x[use][-1]))
    single.months(axis, 170)
    single.finish(figure, axis, f"series/India_rain_{year}_week{week + 1}")


def monsoon_maps(d, truth, week, bias):
    """Mean monsoon rain of IMERG and the three forecasts, or their difference from IMERG."""
    use = np.isin((d["init"] + (7 * week + 4) * DAY).astype("datetime64[M]").astype(int) % 12, (5, 6, 7, 8))
    observed = truth[use, week].mean(axis=0)
    panels = [] if bias else [("IMERG (observed)", observed)]
    panels += [(name, d[f"field_{k}"][use, week, 0].mean(axis=0) - bias * observed) for k, _, name in METHODS]
    bins = np.array([-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8] if bias else [0, 1, 2, 4, 6, 8, 10, 14, 18, 24])
    figure, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 5.6))
    what = "rainfall error against IMERG" if bias else "mean rainfall"
    figure.suptitle(f"Monsoon {what}, {single.ahead(week)} (June-September 2019-2021)", x=0.01, ha="left", fontsize=19, weight="bold")
    for axis, (name, field) in zip(axes, panels):
        image = draw_map(axis, field, d, india_outline(d), "", DRY_WET if bias else MEAN_RAIN, bins)
        axis.set_title(name, loc="center", weight="normal")
        if name != "IMERG (observed)":
            error = field if bias else field - observed
            axis.text(0.98, 0.05, f"error {np.abs(error) @ d['weights'] / d['weights'].sum():.1f}", transform=axis.transAxes, ha="right", fontsize=16)
    plots.colour_bar(figure, image, axes, "mm/day", shrink=0.8)
    single.finish(figure, axes[0], f"maps/monsoon_{'bias' if bias else 'mean'}_week{week + 1}")


def main():
    d = dict(np.load(CACHE))
    truths = load(d)
    fields, normal = {k: d[f"field_{k}"] for k, _, _ in METHODS}, d["field_clim"]
    tables = {}
    for name, (truth, own_normal, weights) in truths.items():
        tables[name] = {k: scores(f[:, :, 0], normal[:, :, 0], truth, own_normal, weights) for k, f in fields.items()}
    temperature = {k: scores(f[:, :, 1], normal[:, :, 1], d["truth"][:, :, 1], normal[:, :, 1], d["weights"]) for k, f in fields.items()}
    limit = scores(d["truth"][:, :, 0], normal[:, :, 0], *truths["IMERG"])

    when = "All India, 312 forecasts in 2019-2021"
    key_plot(tables["IMERG"], "Rainfall against IMERG, forecast weeks 1 to 6", f"{when}, observed: IMERG satellite rainfall", "KEY_rain_against_IMERG", limit=limit)
    key_plot(tables["IMD"], "Rainfall against IMD gauges, forecast weeks 1 to 6", f"{when}, observed: IMD rain gauges", "KEY_rain_against_IMD")
    key_plot(tables["ERA5"], "Rainfall against ERA5, forecast weeks 1 to 6", f"{when}, observed: ERA5", "KEY_rain_against_ERA5")
    key_plot(temperature, "Temperature against ERA5, forecast weeks 1 to 6", f"{when}, observed: ERA5", "KEY_temperature_against_ERA5", "K")
    week3(tables)
    for week in (0, 1, 2):
        for year in (2019, 2020, 2021):
            rain_series(d, truths["IMERG"][0], year, week)
        for bias in (False, True):
            monsoon_maps(d, truths["IMERG"][0], week, bias)
    with open(single.OUT / "scores.csv", "w", newline="") as file:
        table = csv.writer(file)
        table.writerow(["variable", "observed", "forecast", "week", "acc", "rmse", "bias"])
        for variable, observed, entry in [("rain", o, t) for o, t in tables.items()] + [("temperature", "ERA5", temperature)]:
            for k, s in entry.items():
                table.writerows([variable, observed, k, w + 1, *(f"{np.asarray(s[m]).reshape(-1, 6).mean(axis=0)[w]:.3f}" for m in LABELS)] for w in range(6))


if __name__ == "__main__":
    main()
