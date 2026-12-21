"""Maps in the style of the India Meteorological Department (IMD), and maps of skill.

    python figures/meeting/spatial.py [folder]      about a minute, default folder figures/single/9_spatial/

State maps show the departure from normal rain in IMD's five classes. A state's value is the mean of our 1.5 degree
cells inside it (sampled every 0.1 degrees). IMD departures use the IMD normal, forecast departures the ERA5 normal.
Skill maps show the correlation of forecast and observed anomalies over the 312 forecasts, for every cell.
"""

import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as Outline

import observations
import single
from draw import CACHE, DAY, INK, METHODS, WEEKS, day, draw_map, events, india_outline, plots, plt

single.OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single/9_spatial")
CLASSES = [("Large deficient (below −60%)", "#ffe04a"), ("Deficient (−60 to −20%)", "#e8432e"), ("Normal (−20 to +20%)", "#3fae49"),
           ("Excess (+20 to +60%)", "#5cc3ee"), ("Large excess (above +60%)", "#1f5fc4")]
LIMITS = [-60, -20, 20, 60]
SKILL = plt.get_cmap("YlGnBu")


def states(d, valid):
    """Outline of every state, and its share of each cell. Islands and areas below about 3500 km2 are left out."""
    row, column = np.nonzero(d["cells"])
    lat, lon = d["lat"][row], d["lon"][column]
    outlines, shares = [], []
    for feature in json.loads(Path("data/source/india.geojson").read_text())["features"]:
        shape = feature["geometry"]
        polygons = shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]
        rings = [np.array(p[0])[:, :2] for p in polygons]
        low, high = np.min([r.min(axis=0) for r in rings], axis=0), np.max([r.max(axis=0) for r in rings], axis=0)
        if feature["properties"]["shapeISO"] in ("IN-AN", "IN-LD"):
            continue
        grid = np.stack(np.meshgrid(np.arange(low[0], high[0], 0.1), np.arange(low[1], high[1], 0.1)), axis=-1).reshape(-1, 2)
        points = grid[np.any([Outline(r).contains_points(grid) for r in rings], axis=0)]
        if len(points) < 30:
            continue
        distance = (points[:, 1:] - lat) ** 2 + (points[:, :1] - lon) ** 2
        nearest = np.where(valid, distance, np.inf).argmin(axis=1)
        share = np.bincount(nearest, np.cos(np.radians(points[:, 1])), minlength=len(lat))
        outlines.append(Outline.make_compound_path(*(Outline(r[:: max(1, len(r) // 400)], closed=False) for r in rings if np.ptp(r, axis=0).max() > 0.1)))
        shares.append(share / share.sum())
    return outlines, np.array(shares)


def classes(rain, normal, share):
    """Class 0 to 4 of every state. [..., state]"""
    return np.digitize(100 * (rain @ share.T) / (normal @ share.T) - 100, LIMITS)


def state_map(axis, values, outlines, title):
    for outline, value in zip(outlines, values):
        axis.add_patch(PathPatch(outline, fc=CLASSES[value][1], ec="white", lw=0.8))
    axis.set(xlim=(67.5, 97.8), ylim=(7.7, 37.5), aspect=1.08, xticks=[], yticks=[])
    axis.set_title(title, loc="center", weight="normal")
    axis.spines[:].set_visible(False)


def state_row(panels, outlines, title, name):
    figure, axes = plt.subplots(1, 4, figsize=(18.4, 6.6))
    figure.suptitle(title + "\n", x=0.01, ha="left", fontsize=20, weight="bold")
    for axis, (label, values) in zip(axes, panels):
        state_map(axis, values, outlines, label)
        if axis is not axes[0]:
            axis.text(0.98, 0.05, f"{(values == panels[0][1]).sum()} of {len(values)} states\nin the right class", transform=axis.transAxes, ha="right", fontsize=14)
    figure.legend(handles=[Patch(fc=c, label=n) for n, c in CLASSES], loc="outside lower center", ncols=5, fontsize=14)
    single.finish(figure, axes[0], name)
    print(name, [int((values == panels[0][1]).sum()) for _, values in panels[1:]], "of", len(panels[0][1]))


def right_class(d, truth, normal, share):
    """How often a state is in the right class, all monsoon weeks."""
    figure, axis = single.start("States in the right IMD rainfall class", "Monsoon weeks (June-September) 2019-2021, observed: IMD rain gauges, higher is better", (10.5, 6))
    clim, middle = d["field_clim"][:, :, 0], d["init"][:, None] + (7 * np.arange(6) + 4) * DAY
    monsoon = np.isin(middle.astype("datetime64[M]").astype(int) % 12, (5, 6, 7, 8))
    observed, result = classes(truth, normal, share), {}
    for i, (k, colour, label) in enumerate(METHODS):
        hit = (classes(d[f"field_{k}"][:, :, 0], clim, share) == observed).mean(axis=2)
        result[k] = 100 * np.array([hit[monsoon[:, w], w].mean() for w in range(6)])
        drawn = axis.bar(WEEKS + 0.31 * (i - 1), result[k], width=0.29, color=colour, label=label)
        axis.bar_label(drawn, [f"{v:.0f}" for v in result[k]], padding=2, fontsize=12, weight="bold" if k == "ours" else "normal")
    always = 100 * np.mean([(observed[monsoon[:, w], w] == 2).mean() for w in range(6)])
    axis.axhline(always, color=INK, lw=1.8, ls=(0, (4, 3)), label="Always saying normal")
    axis.set(xlabel="Forecast week", xticks=WEEKS, ylabel="Right class [%]")
    single.finish(figure, axis, "states_in_right_class")
    print("right class %:", {k: v.round(1).tolist() for k, v in result.items()}, "always normal", round(always, 1))


def skill_maps(d, forecast_normal, truth, normal, weights, v, week, source):
    """Correlation over time at every cell."""
    observed = truth[:, week] - normal[:, week]
    figure, axes = plt.subplots(1, 3, figsize=(14, 5.6))
    long = ("Rainfall", "Temperature")[v]
    figure.suptitle(f"{long} skill, {single.ahead(week)}: correlation with {source}, 2019-2021", x=0.01, ha="left", fontsize=19, weight="bold")
    for axis, (k, _, label) in zip(axes, METHODS):
        a = d[f"field_{k}"][:, week, v] - forecast_normal[:, week, v]
        a, b = a - a.mean(axis=0), observed - observed.mean(axis=0)
        r = (a * b).sum(axis=0) / np.sqrt((a * a).sum(axis=0) * (b * b).sum(axis=0) + 1e-12)
        r = np.where(weights > 0, r, np.nan)
        image = draw_map(axis, r, d, india_outline(d), "", SKILL, np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]))
        axis.set_title(label, loc="center", weight="normal")
        axis.text(0.98, 0.05, f"mean {np.nansum(r * weights):.2f}", transform=axis.transAxes, ha="right", fontsize=16)
        print(long, source, "week", week + 1, k, round(float(np.nansum(r * weights)), 3))
    plots.colour_bar(figure, image, axes, "correlation", shrink=0.8)
    single.finish(figure, axes[0], f"skill_{long.lower()}_{source}_week{week + 1}")


def main():
    d = dict(np.load(CACHE))
    truths = observations.load(d)
    truth, normal, weights = truths["IMD"]
    clim = d["field_clim"]
    outlines, share = states(d, weights > 0)
    print(len(outlines), "states")
    forecasts = lambda pick, week: [(label, classes(pick(d[f"field_{k}"][:, week, 0]), pick(clim[:, week, 0]), share)) for k, _, label in METHODS]
    for name, title in (("dry", "Driest monsoon week"), ("wet", "Wettest monsoon week")):
        first = events(d)[name][1]
        begin = d["init"][first] + DAY
        for week in range(3):
            source = np.flatnonzero(d["init"] == d["init"][first] - 7 * week * DAY)[0]
            panels = [("IMD (observed)", classes(truth[source, week], normal[source, week], share)), *forecasts(lambda a: a[source], week)]
            state_row(panels, outlines, f"{title}, {day(begin, '%-d %b')} to {day(begin + 6 * DAY)}: rainfall departure, {single.ahead(week)}", f"states_{name}_week{week + 1}")
    for week in (0, 1, 2):
        middle = d["init"] + (7 * week + 4) * DAY
        for year in (2019, 2020, 2021):
            use = (middle >= np.datetime64(f"{year}-06-01")) & (middle < np.datetime64(f"{year}-10-01"))
            mean = lambda a: a[use].mean(axis=0)
            panels = [("IMD (observed)", classes(mean(truth[:, week]), mean(normal[:, week]), share)), *forecasts(mean, week)]
            state_row(panels, outlines, f"Monsoon {year} (June-September): rainfall departure, {single.ahead(week)}", f"states_season_{year}_week{week + 1}")
    right_class(d, truth, normal, share)
    for week in range(4):
        for source in ("IMERG", "IMD"):
            skill_maps(d, clim, *truths[source], 0, week, source)
        skill_maps(d, clim, d["truth"][:, :, 1], clim[:, :, 1], d["weights"], 1, week, "ERA5")


if __name__ == "__main__":
    main()
