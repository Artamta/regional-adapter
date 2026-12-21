"""ENSO, Indian Ocean Dipole, MJO and BSISO: do they help the forecast, and when is it good?

    python figures/meeting/climate_modes.py [folder]     default folder figures/single/11_climate_modes/

Seconds, but a few minutes the first time: the fields are kept in data/climate_modes.npz (delete it to renew them).

1. alone     ACC of a regression on the modes only (modes.py), development years 2017-18 and 2022-24
2. added     RMSE gain when that regression is mixed into our forecast, mixing weights from the other years
3. network   RMSE gain when the network sees the modes: runs mode_* and mode_*_again against see_all and see_all_again
4. active    ACC of raw FuXi, ABC and our model in each state of a mode, start dates 2017-2024 (no choice is made here)
5. phases    maps of the rain anomaly in four phases of an active BSISO: observed, raw FuXi and our model
"control" uses the modes of 7 years earlier. The matched control changes nothing else: a real gain must beat it.
"""

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

import single
from draw import BLUE, DRY_WET, GRAY, GREEN, INK, METHODS, ORANGE, PALE, RED, WEEKS, draw_map, india_outline, plots, plt
from calibrate import cases_for
from data import load_config, load_data, weekly
from evaluate import strong_abc
from modes import read, regression

single.OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single/11_climate_modes")
ALL = ["enso", "iod", "mjo", "bsiso"]
FIELDS = Path("data/climate_modes.npz")
SETS = {"enso": (["enso"], 0), "iod": (["iod"], 0), "mjo": (["mjo"], 0), "bsiso": (["bsiso"], 0), "all": (ALL, 0), "control": (ALL, 7)}
STYLE = {"enso": ("ENSO", RED), "iod": ("Indian Ocean Dipole", ORANGE), "mjo": ("MJO", BLUE), "bsiso": ("BSISO", GREEN),
         "all": ("All four", INK), "expert": ("All four + regression", "#7a5195"), "control": ("Control: modes of 7 years earlier", GRAY)}
MATCHED = {"enso": ("ENSO", RED), "enso_control": ("ENSO of 7 years earlier", "#dba3a0"),
           "mjo": ("MJO", BLUE), "mjo_control": ("MJO of 7 years earlier", "#a9cbf3")}                     # the only change is the year
NAMES = {"tp": "Rainfall", "t2m": "Temperature"}
gain = lambda x, y: 100 * (1 - x / y)


def expected(job):
    torch.set_num_threads(4)
    init, targets, (use, shift) = job
    return regression(load_config(), init, targets, use, shift)


def build():
    """Weekly anomalies of the forecasts, the truth and the regressions on the modes, India cells only."""
    cfg = load_config()
    d = load_data(cfg)
    index = np.sort(np.concatenate([d.split["dev"], d.split["test"]]))
    cells = d.india > 0
    pick = lambda field: field[..., cells].astype(np.float32)
    clim = pick(weekly(d.clim[index]))
    s = {"targets": d.targets, "clim": clim, "cells": cells, "init": d.init[index], "weights": d.india[cells], "dev": np.isin(index, d.split["dev"]),
         "truth": pick(weekly(d.truth[index])) - clim, "raw": pick(weekly(d.forecasts["raw"][index])) - clim}
    s["ours"] = 0
    for run in ("final_unet", "final_fno"):
        stored = np.load(f"runs/{run}/prediction.npz")
        s["ours"] = s["ours"] + (pick(stored["mean"][np.searchsorted(stored["index"], index)]) - clim) / 2
    s["abc"] = np.empty_like(clim)
    for split in ("dev", "test"):
        s["abc"][np.isin(index, d.split[split])] = pick(strong_abc(cfg, d, split)[cases_for(split, d)[1]])
    s["abc"] -= clim
    with Pool(len(SETS)) as pool:
        fields = pool.map(expected, [(s["init"], d.targets, v) for v in SETS.values()])
    grid = xr.open_zarr("data/forecast.zarr")
    np.savez(FIELDS, index=index, lat=grid.lat.values, lon=grid.lon.values, **s, **{f"modes_{k}": pick(f) for k, f in zip(SETS, fields)})


def load():
    if not FIELDS.exists():
        build()
    with np.load(FIELDS) as stored:
        s = dict(stored)
    s["modes"], s["targets"] = {k: s[f"modes_{k}"] for k in SETS}, list(s["targets"])
    s["runs"], dev = {}, s["dev"]
    for name in ["see_all"] + [f"mode_{k}" for k in STYLE | MATCHED]:
        s["runs"][name] = []
        for path in (Path("runs") / name, Path("runs") / f"{name}_again"):
            if (path / "prediction.npz").exists():
                stored = np.load(path / "prediction.npz")
                forecast = stored["mean"][np.searchsorted(stored["index"], s["index"][dev])][..., s["cells"]]
                error = forecast - s["clim"][dev] - s["truth"][dev]
                s["runs"][name].append(np.sqrt(error**2 @ s["weights"]))
    return s


def acc(s, forecast, truth):
    w = s["weights"]
    return (forecast * truth) @ w / np.sqrt((forecast**2 @ w) * (truth**2 @ w))


def grouped(axis, i, count, value, low, high, colour, label):
    x, width = WEEKS + 0.84 / count * (i - (count - 1) / 2), 0.78 / count
    axis.bar(x, value, width=width, color=colour, label=label)
    axis.errorbar(x, value, [value - low, high - value], fmt="none", color=INK, lw=1.1, capsize=3)
    return x


def finish(figure, axis, name, ylabel, columns=3):
    axis.axhline(0, color=INK, lw=1.5)
    axis.set(xlabel="Forecast week", xticks=WEEKS, ylabel=ylabel)
    single.finish(figure, axis, name, columns=columns, fontsize=15)


def report(kind, key, name, value, low, high, seeds=()):
    print(f"{kind:8}{key:5}{name:9}" + " ".join(f"{a:+6.2f}[{b:+.2f},{c:+.2f}]" for a, b, c in zip(value, low, high)),
          *(" ".join(f"{x:+.1f}" for x in seed) for seed in seeds), sep="  ")


def alone(s, v, key):
    dev, truth = s["dev"], s["truth"][s["dev"]]
    figure, axis = single.start(f"{NAMES[key]}: how well can the climate modes forecast on their own?",
                                f"ACC of a regression on the modes, all India, {dev.sum()} forecasts in 2017-18 and 2022-24, lines: 95% intervals", (13, 6.5))
    for i, (k, field) in enumerate([*s["modes"].items(), ("ours", s["ours"])]):
        label, colour = STYLE.get(k, ("Our model", PALE))
        result = plots.with_interval(lambda x: x, acc(s, field[dev], truth)[..., v])
        grouped(axis, i, len(s["modes"]) + 1, *result, colour, label)
        report("alone", key, k, *result)
    finish(figure, axis, f"1_alone_{key}", "ACC", 4)


def added(s, v, key):
    """truth = a x ours + b x modes, per week, a and b from the other years (whole years left out)."""
    dev, w = s["dev"], s["weights"]
    truth, ours = s["truth"][dev][:, :, v], s["ours"][dev][:, :, v]
    year = s["init"][dev].astype("datetime64[Y]").astype(int)
    dot = lambda x, y: (x * y) @ w                                                                         # [start, week]

    def mixed_rmse(extra):
        fields, error = [ours] + extra, np.empty(ours.shape[:2])
        for y in np.unique(year):
            other, now = year != y, year == y
            for week in range(6):
                a = np.array([[dot(p[other, week], q[other, week]).sum() for q in fields] for p in fields])
                b = np.array([dot(p[other, week], truth[other, week]).sum() for p in fields])
                mix = sum(c * f[now, week] for c, f in zip(np.linalg.solve(a, b), fields))
                error[now, week] = np.sqrt((mix - truth[now, week]) ** 2 @ w)
        return error

    alone = mixed_rmse([])
    figure, axis = single.start(f"{NAMES[key]}: gain from adding the climate modes to our forecast",
                                f"Mixing weights from the other years, {dev.sum()} forecasts in 2017-18 and 2022-24, lines: 95% intervals", (13, 6.5))
    for i, (k, field) in enumerate(s["modes"].items()):
        result = plots.with_interval(gain, mixed_rmse([field[dev][:, :, v]]), alone)
        grouped(axis, i, len(s["modes"]), *result, STYLE[k][1], STYLE[k][0])
        report("added", key, k, *result)
    finish(figure, axis, f"2_added_{key}", "Lower RMSE [%]")


def network(s, v, key, style, name):
    base = s["runs"]["see_all"]
    shown = [k for k in style if len(s["runs"][f"mode_{k}"]) == len(base)]
    if not shown:
        return
    figure, axis = single.start(f"{NAMES[key]}: does the network gain from the climate modes?",
                                f"{s['dev'].sum()} forecasts in 2017-18 and 2022-24, lines: 95% intervals, dots: two trainings", (13, 6.5))
    for i, k in enumerate(shown):
        runs = s["runs"][f"mode_{k}"]
        result = plots.with_interval(gain, np.mean(runs, axis=0)[..., v], np.mean(base, axis=0)[..., v])
        seeds = [gain(a[..., v].mean(axis=0), b[..., v].mean(axis=0)) for a, b in zip(runs, base)]
        x = grouped(axis, i, len(shown), *result, style[k][1], style[k][0])
        for y in seeds:
            axis.plot(x, y, "o", ms=6, color="white", mec=INK, mew=1.1, zorder=6)
        report("network", key, k, *result, seeds)
    finish(figure, axis, f"{name}_{key}", "Lower RMSE [%]")


def modes_at(s):
    return pd.read_csv("data/modes.csv", index_col="date", parse_dates=True).reindex(pd.DatetimeIndex(s["init"]), method="ffill")


def active(s, v, key):
    """ACC, weeks 1-2 and 3-4, for the states of each mode on the start date. States with under 30 forecasts are left out."""
    table = modes_at(s)
    month = table.index.month
    size = {m: np.hypot(table[f"{m}1"], table[f"{m}2"]).values for m in ("mjo", "bsiso")}
    summer = (month >= 5) & (month <= 10)
    states = {"enso": [("La Nina", table.enso <= -0.5), ("neutral", table.enso.abs() < 0.5), ("El Nino", table.enso >= 0.5)],
              "iod": [("negative", table.iod <= -0.4), ("neutral", table.iod.abs() < 0.4), ("positive", table.iod >= 0.4)],
              "mjo": [("weak", size["mjo"] < 1), ("active", size["mjo"] >= 1)],
              "bsiso": [("weak", summer & (size["bsiso"] < 1)), ("active", summer & (size["bsiso"] >= 1))]}
    by_method = {k: acc(s, s[k], s["truth"])[..., v] for k, *_ in METHODS}
    weights = plots.block_weights(len(table))
    for mode, options in states.items():
        options = [(name, chosen) for name, chosen in options if np.sum(chosen) >= 30]
        figure, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharey=True)
        extra = ", May to October" if mode == "bsiso" else ""
        figure.suptitle(f"{NAMES[key]}: is the forecast better when {STYLE[mode][0]} is active?\n", x=0.01, ha="left", fontsize=20, weight="bold")
        for axis, (title, weeks) in zip(axes, (("Weeks 1-2", slice(0, 2)), ("Weeks 3-4", slice(2, 4)))):
            for i, (k, colour, label) in enumerate(METHODS):
                a, results, draws = by_method[k][:, weeks].mean(axis=1), [], []
                for _, chosen in options:
                    m = np.asarray(chosen, np.float32)
                    draw = weights @ (a * m) / np.maximum(weights @ m, 1e-6)
                    draws.append(draw)
                    results.append([a[m > 0].mean(), *np.percentile(draw, [2.5, 97.5])])
                value, low, high = np.transpose(results)
                x = np.arange(len(options)) + 0.28 * (i - 1)
                axis.bar(x, value, width=0.26, color=colour, label=label)
                axis.errorbar(x, value, [value - low, high - value], fmt="none", color=INK, lw=1.2, capsize=4)
                difference = np.percentile(draws[-1] - draws[0], [2.5, 97.5])
                print(f"active  {key:4} {mode:6}{title} {k:5}" + "  ".join(f"{n} {r:.2f}" for (n, _), r in zip(options, value)),
                      f" last-first {value[-1] - value[0]:+.2f} [{difference[0]:+.2f},{difference[1]:+.2f}]")
            axis.set_xticks(range(len(options)), [f"{n}\n({int(np.sum(c))} forecasts)" for n, c in options])
            axis.set_title(title + extra, fontsize=17)
            axis.grid(axis="y")
        axes[0].set_ylabel("ACC, 2017-2024")
        single.finish(figure, axes[0], f"4_active_{mode}_{key}")


def phases(s, v, week):
    """Mean rain anomaly in the four phases of an active BSISO, in the order in which they follow each other."""
    table = modes_at(s)
    one, two, month = table.bsiso1.values, table.bsiso2.values, table.index.month
    use = (month >= 5) & (month <= 10) & (np.hypot(one, two) >= 1)
    quarter = np.where(np.abs(one) >= np.abs(two), np.where(one > 0, 0, 2), np.where(two < 0, 1, 3))
    outline, w = india_outline(s), s["weights"]
    rows = [("Observed (ERA5)", s["truth"]), ("Raw FuXi", s["raw"]), ("Our model", s["ours"])]
    figure, axes = plt.subplots(3, 4, figsize=(15, 14))
    figure.suptitle(f"Rainfall in the four phases of the BSISO, {single.ahead(week)} (May-October 2017-2024)\n", x=0.01, ha="left", fontsize=20, weight="bold")
    for column in range(4):
        chosen = use & (quarter == column)
        observed = s["truth"][chosen, week, v].mean(axis=0)
        mean = s["abc"][chosen, week, v].mean(axis=0)
        print(f"phases   week {week + 1} phase {column + 1} improved ABC pattern match {(mean * observed) @ w / np.sqrt((mean**2 @ w) * (observed**2 @ w)):.2f}")
        for axis, (name, field) in zip(axes[:, column], rows):
            mean = field[chosen, week, v].mean(axis=0)
            image = draw_map(axis, mean, s, outline, "", DRY_WET, np.array([-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8]))
            if name == rows[0][0]:
                axis.set_title(f"Phase {column + 1} of 4\n{chosen.sum()} forecasts", loc="center", fontsize=16)
            else:
                match = (mean * observed) @ w / np.sqrt((mean**2 @ w) * (observed**2 @ w))
                axis.text(0.98, 0.05, f"match {match:.2f}", transform=axis.transAxes, ha="right", fontsize=15)
                print(f"phases   week {week + 1} phase {column + 1} {name:12} pattern match {match:.2f}, n {chosen.sum()}")
            if column == 0:
                axis.set_ylabel(name, fontsize=17, weight="bold")
    plots.colour_bar(figure, image, axes, "rain anomaly [mm/day]", shrink=0.6)
    single.finish(figure, axes[0, 0], f"5_bsiso_phases_week{week + 1}")


if __name__ == "__main__":
    s = load()
    for key in NAMES:
        v = s["targets"].index(key)
        for draw in (alone, added, active):
            draw(s, v, key)
        network(s, v, key, STYLE, "3_network")
        network(s, v, key, MATCHED, "3_matched_control")
    for week in range(4):
        phases(s, s["targets"].index("tp"), week)
