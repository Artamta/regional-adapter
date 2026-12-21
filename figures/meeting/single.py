"""Many simple plots of the final model on the test years: one panel and one message each.

    python figures/meeting/single.py [folder]      a few seconds, PNG only, default folder figures/single/

Areas: all India, six regions and the grid cells (1.5 degrees) around ten cities. The 51 members come
from data/members_test.npz (made once by members(), needs the GPU for half a minute).
"""

import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from draw import BLUE, BLUE_RED, CACHE, DAY, DRY_WET, GRAY, INK, METHODS, ORANGE, WEEKS, day, draw_map, events, india_outline, number, pattern, plots, plt

OUT, MEMBERS = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single"), Path("data/members_test.npz")
VARIABLES = [("rain", "rainfall", "mm/day"), ("temperature", "temperature", "K")]
CITIES = {"Delhi": (28.6, 77.2), "Jaipur": (26.9, 75.8), "Ahmedabad": (23.0, 72.6), "Mumbai": (19.1, 72.9), "Hyderabad": (17.4, 78.5),
          "Bengaluru": (13.0, 77.6), "Chennai": (13.1, 80.3), "Kolkata": (22.6, 88.4), "Guwahati": (26.1, 91.7), "Lucknow": (26.8, 80.9)}
BEST = ["1_scores/rmse_temperature", "1_scores/acc_temperature", "1_scores/bias_rain", "2_time_series/error_of_every_forecast/temperature_week1",
        "2_time_series/all_india/India_rain_2020_week1", "2_time_series/all_india/India_rain_2019_week1", "2_time_series/monsoon_total/India_2020_week1",
        "2_time_series/by_month/rain_week1", "2_time_series/by_month/temperature_week1", "2_time_series/cities/Guwahati_temperature_2019-2021_week1",
        "2_time_series/cities/Bengaluru_temperature_2019-2021_week1", "3_time_series_with_range/India_rain_2020_week2", "4_regions_and_cities/region_temperature_week1",
        "5_maps/error_removed_temperature_week1", "7_cases/hot_week2", "7_cases/cold_week2", "7_cases/dry_week3"]      # copied to 0_show_these_first
REGIONS = ("Himalaya", "Northwest", "Ganges plain", "Central", "South", "Northeast")
plt.rcParams.update({"font.size": 15, "axes.titlesize": 19, "axes.titleweight": "bold", "axes.labelsize": 15, "legend.fontsize": 15, "xtick.labelsize": 14,
                     "ytick.labelsize": 14, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "lines.linewidth": 2.6})


def region_of_cells(d):
    row, column = np.nonzero(d["cells"])
    lat, lon = d["lat"][row], d["lon"][column]
    names = np.select([lon >= 88.5, lat >= 31, lat < 18, (lat >= 24) & (lon < 78), lat >= 24], ["Northeast", "Himalaya", "South", "Northwest", "Ganges plain"], "Central")
    return names, lat, lon


def areas(d):
    """Weights of the India cells for every area. {name: [cells]}"""
    names, lat, lon = region_of_cells(d)
    result = {"India": d["weights"] / d["weights"].sum()}
    for region in REGIONS:
        part = d["weights"] * (names == region)
        result[region] = part / part.sum()
    for city, (a, b) in CITIES.items():
        result[city] = np.eye(len(lat))[((lat - a) ** 2 + (lon - b) ** 2).argmin()]
    return result


def members(d):
    """The 51 final members, averaged over every area. [start, member, week, variable, area]"""
    from calibrate import calibrate, forecast_mean
    from data import load_config, weekly
    options = load_config()["calibration"]
    _, data, cases, rows, mean = forecast_mean("runs/final_unet+runs/final_fno", "test", options)
    cells = data.india > 0
    assert np.abs(mean[rows][..., cells] - d["field_ours"]).max() < 0.02                    # the same forecast as in runs/final_test
    ensemble = calibrate(mean[..., cells], None, weekly(data.truth[cases])[..., cells], data.init[cases], rows, data.india[cells], 0, options, "cuda")
    weights = np.stack(list(areas(d).values()), axis=1).astype(np.float32)
    np.savez(MEMBERS, areas=list(areas(d)), members=ensemble.cpu().numpy() @ weights)


def start(title, subtitle, size=(12, 5.6)):
    figure, axis = plt.subplots(figsize=size)
    axis.set_title(title, pad=34)
    axis.text(0, 1.025, subtitle, transform=axis.transAxes, fontsize=14, color="#46505c")
    axis.grid(axis="y")
    return figure, axis


def finish(figure, axis, name, columns=4, **legend):
    if axis.get_legend_handles_labels()[0]:
        figure.legend(*axis.get_legend_handles_labels(), loc="outside lower center", ncols=columns, **legend)
    path = OUT / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(figure)


def apart(values, axis, gap=0.055):
    """Heights for the labels of `values`, moved apart where they would overlap."""
    order, gap = np.argsort(values), gap * np.ptp(axis.get_ylim())
    heights = np.array(values, float)
    for low, high in zip(order[:-1], order[1:]):
        push = gap - (heights[high] - heights[low])
        if push > 0:
            heights[low], heights[high] = heights[low] - push / 2, heights[high] + push / 2
    return heights


def months(axis, period):
    dates = plots.matplotlib.dates
    axis.xaxis.set_major_locator(dates.MonthLocator(bymonth=range(1, 13) if period < 400 else (1, 4, 7, 10)))
    axis.xaxis.set_major_formatter(dates.DateFormatter("%b" if period < 400 else "%b %Y"))


def curves(d, area, v, week, anomaly):
    """Middle day of the target week and the area mean of every forecast."""
    weights, ground = areas(d)[area], d["field_clim"][:, week, v] if anomaly else 273.15 * v         # °C
    get = lambda field: (field[:, week, v] - ground) @ weights
    return d["init"] + (7 * week + 4) * DAY, {"truth": get(d["truth"]), "clim": get(d["field_clim"]), **{k: get(d[f"field_{k}"]) for k, _, _ in METHODS}}


def place(area):
    return "All India" if area == "India" else f"{area} area" if area in CITIES else area


def ahead(week):
    return f"{week + 1} week{'s' * (week > 0)} ahead"


def rmse(a, b):
    return np.sqrt(((a - b) ** 2).mean())


def series(d, folder, area, v, week, first, last, anomaly):
    """ERA5, raw FuXi and our model."""
    x, y = curves(d, area, v, week, anomaly)
    use = (x >= np.datetime64(first)) & (x <= np.datetime64(last))
    x, y = x[use], {k: a[use] for k, a in y.items()}
    short, long, unit = VARIABLES[v]
    years = first[:4] if first[:4] == last[:4] else f"{first[:4]}-{last[:4]}"
    figure, axis = start(f"{place(area)}: weekly {long}{' anomaly' if anomaly else ''} {years}, {ahead(week)}",
                         f"RMSE of these weeks: raw FuXi {rmse(y['raw'], y['truth']):.2f}, our model {rmse(y['ours'], y['truth']):.2f} {unit}")
    if anomaly:
        axis.axhline(0, color=GRAY, lw=1.2)
    axis.plot(x, y["truth"], color=INK, lw=3, label="ERA5 (observed)")
    axis.plot(x, y["raw"], color=ORANGE, lw=2.2, label="Raw FuXi")
    axis.plot(x, y["ours"], color=BLUE, lw=3, label="Our model")
    axis.set(ylabel=f"{unit}" if v == 0 or anomaly else "°C", xlim=(np.datetime64(first), np.datetime64(last)))
    if v == 0 and not anomaly:
        axis.set_ylim(0, None)
    months(axis, (np.datetime64(last) - np.datetime64(first)).astype(int))
    finish(figure, axis, f"{folder}/{area.replace(' ', '_')}_{short}_{first[:4]}{'' if last[:4] == first[:4] else '-' + last[:4]}_week{week + 1}")


def band(d, area, v, week, first, last):
    """Our 51 members as a band, with ERA5 on top."""
    stored = np.load(MEMBERS)
    own = stored["members"][:, :, week, v, list(stored["areas"]).index(area)]
    x, y = curves(d, area, v, week, False)
    low, high = np.percentile(own - 273.15 * v, [5, 95], axis=1)
    inside = 100 * ((y["truth"] >= low) & (y["truth"] <= high)).mean()                    # over all three years
    use = (x >= np.datetime64(first)) & (x <= np.datetime64(last))
    short, long, unit = VARIABLES[v]
    shift = y["clim"][use] if v else 0
    figure, axis = start(f"{place(area)}: {long}{' anomaly' if v else ''} {first[:4]} with uncertainty, {ahead(week)}",
                         f"Over 2019-2021, {inside:.0f}% of the observed weeks fall inside our 90% range")
    axis.fill_between(x[use], low[use] - shift, high[use] - shift, color=BLUE, alpha=0.2, lw=0, label="Our 90% range")
    axis.plot(x[use], y["ours"][use] - shift, color=BLUE, label="Our model")
    axis.plot(x[use], y["truth"][use] - shift, color=INK, lw=3, label="ERA5 (observed)")
    axis.set(ylabel=unit, xlim=(np.datetime64(first), np.datetime64(last)))
    if v == 0:
        axis.set_ylim(0, None)
    months(axis, (np.datetime64(last) - np.datetime64(first)).astype(int))
    finish(figure, axis, f"3_time_series_with_range/{area.replace(' ', '_')}_{short}_{first[:4]}_week{week + 1}")


def monsoon_total(d, area, year, week):
    """Rain adding up from June to September, from forecasts seven days apart."""
    weights, first = areas(d)[area], np.datetime64(f"{year}-06-01")
    target = d["init"] + (7 * week + 1) * DAY                                               # first day of the target week
    chain = [np.flatnonzero(target >= first)[0]]
    while target[chain[-1]] + 13 * DAY <= np.datetime64(f"{year}-09-30"):
        chain.append(np.flatnonzero(target == target[chain[-1]] + 7 * DAY)[0])
    x = np.r_[target[chain[0]], target[chain] + 7 * DAY]
    total = {k: np.r_[0, 7 * np.cumsum(d[k][chain, week, 0] @ weights)] for k in ("truth", "field_raw", "field_ours")}
    miss = lambda k: f"{number(100 * (total[k][-1] / total['truth'][-1] - 1), 0)}%"
    figure, axis = start(f"{place(area)}: monsoon rain adding up, {year}, {ahead(week)}", f"Season total against ERA5: raw FuXi {miss('field_raw')}, our model {miss('field_ours')}")
    for k, colour, label in (("truth", INK, "ERA5 (observed)"), ("field_raw", ORANGE, "Raw FuXi"), ("field_ours", BLUE, "Our model")):
        axis.plot(x, total[k], color=colour, lw=3.2, label=label)
    axis.set(ylabel="mm since 1 June", ylim=(0, None), xlim=(first, x[-1]))
    for (k, t), height, colour in zip(total.items(), apart([t[-1] for t in total.values()], axis), (INK, ORANGE, BLUE)):
        axis.annotate(f"{t[-1]:.0f}", (x[-1], height), xytext=(8, 0), textcoords="offset points", va="center", weight="bold", color=colour)
    months(axis, 100)
    finish(figure, axis, f"2_time_series/monsoon_total/{area}_{year}_week{week + 1}")
    print("total", area, year, week + 1, {k: round(float(t[-1])) for k, t in total.items()})


def every_forecast(d, v, week):
    """The RMSE over the map of every single forecast."""
    short, long, unit = VARIABLES[v]
    x = d["init"] + (7 * week + 4) * DAY
    error = {k: np.sqrt((d[f"field_{k}"] - d["truth"])[:, week, v] ** 2 @ d["weights"]) for k in ("raw", "ours")}
    figure, axis = start(f"{long.capitalize()}: error of every forecast, {ahead(week)}", f"RMSE over India. Our error is lower in {100 * (error['ours'] < error['raw']).mean():.0f}% of the 312 forecasts")
    axis.fill_between(x, error["raw"], error["ours"], where=error["ours"] < error["raw"], interpolate=True, color=BLUE, alpha=0.13, lw=0)
    axis.plot(x, error["raw"], color=ORANGE, lw=2, label="Raw FuXi")
    axis.plot(x, error["ours"], color=BLUE, lw=2, label="Our model")
    axis.set(ylabel=unit, ylim=(0, None), xlim=(x[0], x[-1]))
    months(axis, 1000)
    finish(figure, axis, f"2_time_series/error_of_every_forecast/{short}_week{week + 1}")
    print("wins", short, week + 1, round(float((error["ours"] < error["raw"]).mean()), 3))


def by_month(d, v, week):
    """Average year: mean rain of every calendar month, or the size of the mean temperature error at a cell."""
    short, long, unit = VARIABLES[v]
    month = (d["init"] + (7 * week + 4) * DAY).astype("datetime64[M]").astype(int) % 12
    mean = lambda field: np.stack([field[month == m, week, v].mean(axis=0) for m in range(12)])
    truth, fields = mean(d["truth"]), {k: mean(d[f"field_{k}"]) for k in ("raw", "ours")}
    if v == 0:
        bars = [("ERA5 (observed)", INK, truth @ d["weights"])] + [(label, colour, fields[k] @ d["weights"]) for k, colour, label in (METHODS[0], METHODS[2])]
        figure, axis = start(f"All India: mean rainfall by month, {ahead(week)}", "Mean of 2019-2021")
    else:
        bars = [(label, colour, np.abs(fields[k] - truth) @ d["weights"]) for k, colour, label in (METHODS[0], METHODS[2])]
        figure, axis = start(f"Temperature bias by month, {ahead(week)}", "Size of the mean error at a grid cell, averaged over India, 2019-2021")
    for i, (label, colour, height) in enumerate(bars):
        axis.bar(np.arange(12) + (i - (len(bars) - 1) / 2) * 0.27, height, width=0.24, color=colour, label=label)
    axis.set(xticks=range(12), xticklabels=[pd.Timestamp(2020, m, 1).strftime("%b") for m in range(1, 13)], ylabel=unit)
    axis.tick_params(axis="x", length=0)
    finish(figure, axis, f"2_time_series/by_month/{short}_week{week + 1}")


def score(d, v, metric):
    short, long, unit = VARIABLES[v]
    label, better = {"acc": ("ACC", "higher"), "rmse": ("RMSE", "lower"), "bias": ("Mean absolute bias", "lower")}[metric]
    figure, axis = start(f"{long.capitalize()}: {label} by forecast week", f"All India, 312 forecasts in 2019-2021, {better} is better", (9, 6))
    lines = {}
    for k, colour, name in ([] if metric == "acc" else [("clim", GRAY, "Climatology")]) + METHODS:
        error = d[f"field_{k}"][:, :, v] - d["truth"][:, :, v]
        y = {"acc": lambda: d[f"acc_{k}"][0, :, v], "rmse": lambda: np.sqrt(error**2 @ d["weights"]).mean(axis=0),
             "bias": lambda: np.abs(error.mean(axis=0)) @ d["weights"]}[metric]()
        axis.plot(WEEKS, y, color=colour, marker="o" if k != "clim" else None, ms=9, lw=3, ls="--" if k == "abc" else "-", label=name)
        lines[k] = y
    axis.set(xlabel="Forecast week", xticks=WEEKS, xlim=(0.4, 6.6), ylabel=label + ("" if metric == "acc" else f" [{unit}]"), ylim=(0, 1 if metric == "acc" else 1.12 * axis.dataLim.y1))
    for week, shift, side in ((0, -12, "right"), (5, 12, "left")):
        ends = [lines["raw"][week], lines["ours"][week]]
        for value, height, colour in zip(ends, apart(ends, axis), (ORANGE, BLUE)):
            axis.annotate(f"{value:.2f}", (WEEKS[week], height), xytext=(shift, 0), textcoords="offset points", ha=side, va="center", fontsize=14, weight="bold", color=colour)
    finish(figure, axis, f"1_scores/{metric}_{short}", handlelength=2.6)


def places(d, v, week, names, kind):
    """RMSE of the map inside every area, averaged over the forecasts as in evaluate.py (a city is one cell, so over time)."""
    short, long, unit = VARIABLES[v]
    square, weights = {k: (d[f"field_{k}"] - d["truth"])[:, week, v] ** 2 for k in ("raw", "ours")}, areas(d)
    values = {name: [np.sqrt((square[k] @ weights[name]).mean()) if kind == "city" else np.sqrt(square[k] @ weights[name]).mean() for k in ("raw", "ours")] for name in names}
    order = sorted(values, key=lambda n: values[n][0] - values[n][1])
    figure, axis = start(f"{long.capitalize()} error by {kind}, {ahead(week)}", f"RMSE in {unit}, 2019-2021, raw FuXi (orange) to our model (blue)", (10, 0.6 * len(order) + 2))
    top = max(max(x) for x in values.values())
    for y, name in enumerate(order):
        raw, ours = values[name]
        axis.plot([raw, ours], [y, y], color="#cfd4d1", lw=5, zorder=1, solid_capstyle="round")
        axis.scatter(raw, y, s=130, color=ORANGE, zorder=3)
        axis.scatter(ours, y, s=130, color=BLUE, zorder=3)
        axis.text(1.1 * top, y, f"{number(100 * (ours / raw - 1), 0)}%", va="center", ha="right", weight="bold")
    axis.set(yticks=range(len(order)), yticklabels=order, xlim=(0, 1.11 * top), ylim=(-0.6, len(order) - 0.4))
    axis.grid(axis="y", visible=False)
    axis.grid(axis="x")
    axis.tick_params(axis="y", length=0)
    finish(figure, axis, f"4_regions_and_cities/{kind}_{short}_week{week + 1}")


def one_map(d, values, title, subtitle, cmap, bins, label, name):
    figure, axis = plt.subplots(figsize=(7.6, 7.6))
    image = draw_map(axis, values, d, india_outline(d), "", cmap, np.array(bins))
    axis.set_title(title, pad=30)
    axis.text(0, 1.015, subtitle, transform=axis.transAxes, fontsize=14, color="#46505c")
    plots.colour_bar(figure, image, axis, label, shrink=0.75)
    finish(figure, axis, name)


def gain_map(d, v, week):
    error = lambda k: np.sqrt(((d[f"field_{k}"] - d["truth"])[:, week, v] ** 2).mean(axis=0))
    gain = 100 * (1 - error("ours") / error("raw"))
    one_map(d, gain, f"{VARIABLES[v][1].capitalize()}, week {week + 1}: error removed from FuXi", f"Our RMSE is lower than raw FuXi on {100 * (gain > 0) @ d['weights']:.0f}% of India",
            BLUE_RED.reversed(), [-60, -40, -20, -10, -5, 5, 10, 20, 40, 60], "lower RMSE than raw FuXi [%]", f"5_maps/error_removed_{VARIABLES[v][0]}_week{week + 1}")


def bias_map(d, v, k, label):
    bias = (d[f"field_{k}"] - d["truth"])[:, :, v].mean(axis=(0, 1))
    one_map(d, bias, f"{label}: mean {VARIABLES[v][1]} bias", f"Weeks 1-6, 2019-2021, mean absolute bias {np.abs(bias) @ d['weights']:.2f} {VARIABLES[v][2]}", BLUE_RED,
            [-3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3], f"forecast minus ERA5 [{VARIABLES[v][2]}]", f"5_maps/bias_{VARIABLES[v][0]}_{'raw_fuxi' if k == 'raw' else 'our_model'}")


def scatter(d, v, week):
    """Every city and every forecast, before and after."""
    short, long, unit = VARIABLES[v]
    for k, colour, label in (METHODS[0], METHODS[2]):
        pairs = [curves(d, city, v, week, False)[1] for city in CITIES]
        x, y = (np.concatenate([p[key] for p in pairs]) for key in ("truth", k))
        figure, axis = start(f"{label}: weekly {long} in ten cities", f"2019-2021, {ahead(week)}, RMSE {rmse(x, y):.2f} {VARIABLES[v][2]}, correlation {np.corrcoef(x, y)[0, 1]:.2f}", (7.4, 7.4))
        limits = (0, 45) if v == 0 else (8, 42)
        axis.plot(limits, limits, color=INK, lw=1.5)
        axis.scatter(x, y, s=14, color=colour, alpha=0.35, lw=0)
        unit = unit if v == 0 else "°C"
        axis.set(xlim=limits, ylim=limits, aspect=1, xlabel=f"ERA5 [{unit}]", ylabel=f"Forecast [{unit}]")
        print(short, k, "points outside the plot", int(((x > limits[1]) | (y > limits[1]) | (x < limits[0]) | (y < limits[0])).sum()), "of", len(x))
        finish(figure, axis, f"6_scatter/cities_{short}_week{week + 1}_{'raw_fuxi' if k == 'raw' else 'our_model'}")


def case_row(d, name, week):
    """Observed, raw FuXi and our model for one of the case studies."""
    v, first = events(d)[name]
    source = np.flatnonzero(d["init"] == d["init"][first] - 7 * week * DAY)[0]
    title = {"dry": "Driest monsoon week", "wet": "Wettest monsoon week", "hot": "Hottest week", "cold": "Coldest winter week"}[name]
    begin, clim = d["init"][first] + DAY, d["field_clim"]
    cmap, bins = ((DRY_WET, [-16, -8, -4, -2, -1, 1, 2, 4, 8, 16]), (BLUE_RED, [-6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6]))[v]
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    figure.suptitle(f"{title}, {day(begin, '%-d %b')} to {day(begin + 6 * DAY)}: forecast {ahead(week)}", x=0.01, ha="left", fontsize=19, weight="bold")
    for axis, k, label in zip(axes, ("truth", "raw", "ours"), ("ERA5 (observed)", "Raw FuXi", "Our model")):
        field = d["truth"] if k == "truth" else d[f"field_{k}"]
        image = draw_map(axis, (field - clim)[source, week, v], d, india_outline(d), "", cmap, np.array(bins))
        axis.set_title(label, loc="center", weight="normal")
        if k != "truth":
            axis.text(0.98, 0.05, f"ACC {number(pattern(field, source, week, v, d), 2).lstrip('+')}", transform=axis.transAxes, ha="right", fontsize=16)
    plots.colour_bar(figure, image, axes, ("rainfall", "temperature")[v] + f" anomaly [{VARIABLES[v][2]}]", shrink=0.8)
    finish(figure, axes[0], f"7_cases/{name}_week{week + 1}")


def region_map(d):
    names, _, _ = region_of_cells(d)
    colours = plots.matplotlib.colors.ListedColormap(["#c9d9ee", "#f3d9b8", "#dfe6c4", "#f0c9c9", "#c6e3dc", "#dccfe8"])
    figure, axis = plt.subplots(figsize=(7, 7.4))
    draw_map(axis, np.array([REGIONS.index(n) for n in names], float), d, india_outline(d), "", colours, np.arange(-0.5, 6), "neither")
    axis.set_title("Regions and city cells used in the plots", pad=12)
    for region, x, y in zip(REGIONS, (77, 72.6, 83.2, 80, 77, 93.3), (34.2, 28.4, 24.7, 20.6, 15.4, 29.3)):
        axis.text(x, y, region, ha="center", fontsize=14, weight="bold", zorder=6)
    for city, (a, b) in CITIES.items():
        left = city in ("Bengaluru", "Jaipur")
        axis.scatter(b, a, s=28, color=INK, zorder=6)
        axis.text(b + (-0.4 if left else 0.4), a - 0.3, city, ha="right" if left else "left", fontsize=11.5, zorder=6)
    finish(figure, axis, "4_regions_and_cities/map_of_regions")


def jobs():
    """Everything to draw, as (function, arguments)."""
    whole = ("2019-01-01", "2021-12-31")
    for v in (0, 1):
        yield from ((score, (v, metric)) for metric in ("acc", "rmse", "bias"))
        yield from ((places, (v, week, names, kind)) for week in (0, 1) for names, kind in ((REGIONS, "region"), (tuple(CITIES), "city")))
        yield from ((gain_map, (v, week)) for week in (0, 1, 3))
        yield from ((bias_map, (v, k, label)) for k, label in (("raw", "Raw FuXi"), ("ours", "Our model")))
        yield scatter, (v, 0)
        yield from ((every_forecast, (v, week)) for week in (0, 1, 3))
        yield from ((by_month, (v, week)) for week in (0, 1))
    for year in (2019, 2020, 2021):
        yield from ((series, ("2_time_series/all_india", "India", 0, week, f"{year}-05-15", f"{year}-10-31", False)) for week in (0, 1))
        yield from ((series, ("2_time_series/all_india", "India", 1, week, f"{year}-01-01", f"{year}-12-31", True)) for week in (0, 1))
        yield from ((monsoon_total, ("India", year, week)) for week in (0, 1))
        yield band, ("India", 0, 1, f"{year}-05-15", f"{year}-10-31")
        yield band, ("India", 1, 1, f"{year}-01-01", f"{year}-12-31")
    for city in CITIES:
        yield series, ("2_time_series/cities", city, 1, 0, *whole, False)
        yield series, ("2_time_series/cities", city, 0, 0, "2020-05-15", "2020-10-31", False)
    for region in REGIONS:
        yield series, ("2_time_series/regions", region, 1, 0, "2020-01-01", "2020-12-31", True)
        yield series, ("2_time_series/regions", region, 0, 0, "2020-05-15", "2020-10-31", False)
    yield from ((case_row, (name, week)) for name in ("dry", "hot", "cold", "wet") for week in (0, 1))
    yield from ((case_row, (name, 2)) for name in ("dry", "hot"))
    yield region_map, ()


def run(job):
    function, arguments = job
    function(run.fields, *arguments)


if __name__ == "__main__":
    run.fields = dict(np.load(CACHE))
    if not MEMBERS.exists():
        members(run.fields)
    everything = list(jobs())
    with ProcessPoolExecutor(16) as pool:
        list(pool.map(run, everything))
    (OUT / "0_show_these_first").mkdir(exist_ok=True)
    for i, name in enumerate(BEST, 1):
        shutil.copy(OUT / f"{name}.png", OUT / f"0_show_these_first/{i:02d}_{name.split('/', 1)[1].replace('/', '_')}.png")
    print(len(everything), "jobs,", len(list(OUT.rglob("*.png"))), "plots in", OUT)
