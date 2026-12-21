"""Draw every figure in figures/:  python plots.py  (test years, final model)"""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap

from data import load_config, load_data
from data import weekly
from evaluate import UNITS, load_abc

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL = "updated_x5"
BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
DIVERGING = LinearSegmentedColormap.from_list("diverging", ["#0e3d7e", BLUE, "#efefef", "#ec4647", "#8f1d1e"])
RAIN = LinearSegmentedColormap.from_list("rain", ["#f4f8fe", "#84b9f3", BLUE, "#0e3d7e"])
NAMES = {"tp": "Rainfall", "t2m": "2 m temperature"}
STYLES = {      # method -> label, colour, line style
    "raw": ("Raw FuXi", ORANGE, "-"), "ABC": ("ABC", AQUA, "-"), MODEL: ("Our model", BLUE, "-"),
    "ABC_calibrated": ("ABC, tuned spread", INK, ":"), "climatology": ("Climatology", GRAY, "--"),
}
plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2",
    "axes.titlelocation": "left", "axes.titlesize": 10.5, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "grid.color": "#e7e7e7", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "legend.frameon": False, "figure.constrained_layout.use": True,
})


def save(figure, name, title):
    figure.suptitle(title, x=0.01, ha="left", fontsize=12.5, fontweight="bold")
    figure.savefig(f"figures/{name}.png", dpi=150)
    plt.close(figure)


def scores_by_week(table):
    figure, axes = plt.subplots(2, 3, figsize=(11.5, 6.6), sharex=True)
    metrics = {"rmse": "RMSE", "crps": "CRPS (all members)", "acc": "Anomaly correlation"}
    for row, v in zip(axes, NAMES):
        for axis, (metric, label) in zip(row, metrics.items()):
            for method, (name, colour, line) in STYLES.items():
                part = table[(table.method == method) & (table.variable == v)]
                if part[metric].notna().any() and not (method == "ABC_calibrated" and metric != "crps"):
                    axis.plot(part.week, part[metric], line, color=colour, lw=2, label=name, zorder=3 if line == ":" else 2)
            axis.set_title(f"{NAMES[v]}: {label}" + ("" if metric == "acc" else f" [{UNITS[v]}]"))
            axis.set_ylim(bottom=0)
            axis.grid(axis="y")
    for axis in axes[1]:
        axis.set_xlabel("Lead week")
    handles = {l: h for axis in axes[0] for h, l in zip(*axis.get_legend_handles_labels())}
    figure.legend(handles.values(), handles.keys(), loc="outside lower center", ncols=5)
    save(figure, "scores_by_week", "Scores by lead week, India, test years 2019-2021")


def draw_map(axis, field, grid, title, **colours):
    lat, lon, cells = grid
    image = axis.pcolormesh(lon, lat, np.where(cells, field, np.nan), **colours)
    path = Path("data/source/india.geojson")
    if path.exists():
        for feature in json.loads(path.read_text())["features"]:
            shape = feature["geometry"]
            for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
                axis.plot(*np.array(polygon[0])[:, :2].T, color=INK, lw=0.25, alpha=0.6)
    axis.set(xlim=(66, 99), ylim=(5, 38.5), aspect=1.08, xticks=[], yticks=[], title=title)
    axis.spines[:].set_visible(False)
    return image


def bias_maps(forecasts, truth, grid):
    figure, axes = plt.subplots(2, 3, figsize=(10.5, 7.4))
    for v, (row, name) in enumerate(zip(axes, NAMES)):
        limit = (4, 3)[v]
        for axis, method in zip(row, ("raw", "ABC", MODEL)):
            bias = (forecasts[method] - truth)[:, :, v].mean(axis=(0, 1))
            image = draw_map(axis, bias, grid, f"{NAMES[name]}: {STYLES[method][0]}", cmap=DIVERGING, vmin=-limit, vmax=limit)
        figure.colorbar(image, ax=row, shrink=0.75, extend="both", label=f"forecast - ERA5 [{UNITS[name]}]")
    save(figure, "bias_maps", "Mean bias over weeks 1-6, test years 2019-2021")


def gain_maps(forecasts, truth, grid):
    figure, axes = plt.subplots(2, 2, figsize=(8, 7.4))
    rmse = {m: np.sqrt(((forecasts[m] - truth) ** 2).mean(axis=0)) for m in ("ABC", MODEL)}      # [6, V, H, W]
    for v, (row, name) in enumerate(zip(axes, NAMES)):
        for axis, (label, weeks) in zip(row, {"weeks 1-2": slice(0, 2), "weeks 3-6": slice(2, 6)}.items()):
            gain = 100 * (1 - rmse[MODEL][weeks, v].mean(axis=0) / rmse["ABC"][weeks, v].mean(axis=0))
            better = 100 * (gain[grid[2]] > 0).mean()
            image = draw_map(axis, gain, grid, f"{NAMES[name]}, {label}\nbetter in {better:.0f}% of cells",
                             cmap=DIVERGING.reversed(), vmin=-20, vmax=20)
    figure.colorbar(image, ax=axes, shrink=0.6, extend="both", label="RMSE gain over ABC [%], blue = our model is better")
    save(figure, "gain_over_abc", "Where our model beats ABC, test years 2019-2021")


def example_maps(forecasts, truth, init, grid, india, week=1):
    """Rainfall of a typical case: the wet-season start with the median error of our model."""
    season = np.flatnonzero(np.isin(init.astype("datetime64[M]").astype(int) % 12 + 1, (6, 7, 8)))
    error = (((forecasts[MODEL] - truth)[season, week, 0] ** 2) * india).sum(axis=(-2, -1))
    case = season[np.argsort(error)[len(error) // 2]]
    figure, axes = plt.subplots(1, 4, figsize=(12.5, 3.9))
    fields = {"ERA5 (observed)": truth, **{STYLES[m][0]: forecasts[m] for m in ("raw", "ABC", MODEL)}}
    for axis, (name, field) in zip(axes, fields.items()):
        image = draw_map(axis, field[case, week, 0], grid, name, cmap=RAIN, vmin=0, vmax=20)
    figure.colorbar(image, ax=axes, shrink=0.8, extend="max", label="mm/day")
    save(figure, "example_week2_rain", f"Week {week + 1} rainfall, forecast started {str(init[case])[:10]} (median-error case)")


def training_year_skill(as_released, matched):
    """Skill of debiased FuXi for week 2, year by year. The first years have no error history."""
    figure, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    years = as_released.init.astype("datetime64[Y]").astype(int) + 1970
    shown = np.arange(2005, 2027)
    for v, (axis, name) in enumerate(zip(axes, NAMES)):
        axis.axvspan(2004.5, 2016.5, color="#f1f1f1", lw=0)
        axis.axhline(0, color="#c2c2c2", lw=1)
        for data, colour, label in ((as_released, ORANGE, "FuXi as released"), (matched, BLUE, "After skill matching")):
            mse = lambda f: (((f - data.truth)[:, 1, v] ** 2) * data.india).sum(axis=(-2, -1))
            error, reference = mse(data.forecasts["debias"]), mse(data.clim)
            skill = [1 - np.nanmean(error[years == y]) / np.nanmean(reference[years == y]) for y in shown]
            axis.plot(shown, skill, color=colour, lw=2, marker="o", ms=5, label=label)
        axis.set(title=NAMES[name], ylim=(-0.2, 1), xticks=range(2005, 2027, 5))
        axis.text(2005, 0.93, "FuXi was trained on these years", color=MUTED, fontsize=9)
        axis.grid(axis="y")
    axes[0].set_ylabel("Skill over climatology (1 = perfect)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "training_year_skill", "Week-2 skill of debiased FuXi drops after its training years")


def ablations():
    """RMSE gain over ABC of the main variants on the development years."""
    order = {
        "updated_x5": "Final model", "default_x5": "no yearly update", "default": "one network", "vit": "one network, ViT",
        "unet_only": "one network, no transformer", "cnn": "one network, plain CNN", "mean_only": "ensemble mean only",
        "daily": "daily input", "each_member": "every member on its own", "crps": "CRPS loss only",
        "no_matching": "no skill matching", "persistence": "no network: Persistence++", "raw_only": "from raw FuXi",
    }
    table = pd.concat([pd.read_csv(f"runs/{n}/scores_dev.csv").query("method == @n") for n in order if n != "persistence"])
    table = pd.concat([table, pd.read_csv(f"runs/{MODEL}/scores_dev.csv").query("method in ('ABC', 'persistence')")])
    table["late"] = table.week > 2
    rmse = table.groupby(["method", "variable", "late"]).rmse.mean()
    figure, axes = plt.subplots(1, 2, figsize=(11, 5.4), sharey=True)
    for axis, v in zip(axes, NAMES):
        axis.axvline(0, color=GRAY, lw=1)
        for y, name in enumerate(order):
            for late, colour, label in ((False, BLUE, "Weeks 1-2"), (True, ORANGE, "Weeks 3-6")):
                gain = 100 * (1 - rmse[name, v, late] / rmse["ABC", v, late])
                axis.plot(gain, y, "o", ms=8, color=colour, mec="white", mew=1, label=label if y == 0 else None)
        axis.set(title=NAMES[v], xlabel="RMSE gain over ABC [%], right is better", yticks=range(len(order)), yticklabels=order.values())
        axis.grid()
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "ablations", "Ablations, development years 2017-2018 and 2022-2026")


if __name__ == "__main__":
    Path("figures").mkdir(exist_ok=True)
    cfg = load_config()
    with ThreadPoolExecutor(2) as pool:
        data, as_released = pool.map(load_data, (cfg, load_config(["data.match_skill=false"])))
    stored = np.load(f"runs/{MODEL}/prediction.npz")

    index = data.split["test"]
    forecasts = {name: weekly(field[index]) for name, field in data.forecasts.items()}
    forecasts[MODEL] = stored["mean"][np.searchsorted(stored["index"], index)]
    forecasts["ABC"] = load_abc(cfg, data, index)
    truth = weekly(data.truth[index])
    coords = xr.open_zarr(f"{cfg['paths']['cache']}/forecast.zarr")
    grid = coords.lat.values, coords.lon.values, data.india > 0

    scores_by_week(pd.read_csv(f"runs/{MODEL}/scores_test.csv"))
    bias_maps(forecasts, truth, grid)
    gain_maps(forecasts, truth, grid)
    example_maps(forecasts, truth, data.init[index], grid, data.india)
    training_year_skill(as_released, data)
    ablations()
