"""Paper figures of one run, at ICML text width (PNG with a title, PDF without).

    python plots.py runs/updated_x5 --split test        draw everything
    python plots.py runs/updated_x5 --only bias_maps    redraw one figure, takes seconds

The numbers are computed once and kept in data/figures-<run>-<split>.npz; --recompute
renews them. Numbers in titles come from the data, so another run needs no edits.
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as Outline

matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE, AQUA, GRAY, INK, MUTED = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
COLOURS = {"ours": BLUE, "raw": ORANGE, "abc": AQUA, "climatology": GRAY, "persistence": INK}
LABELS = {"ours": "Our model", "raw": "Raw FuXi", "abc": "ABC", "climatology": "Climatology",
          "persistence": "Persistence++ alone", "truth": "ERA5 (observed)"}
NAMES, UNITS = {"tp": "Rainfall", "t2m": "2 m temperature"}, {"tp": "mm/day", "t2m": "K"}
GROUPS = {"weeks 1-2": slice(0, 2), "weeks 3-6": slice(2, 6)}
WEEKS = np.arange(1, 7)
BLUE_RED = LinearSegmentedColormap.from_list("blue_red", ["#0e3d7e", BLUE, "#efefef", "#ec4647", "#8f1d1e"])
RAIN = LinearSegmentedColormap.from_list("rain", ["#f4f8fe", "#84b9f3", BLUE, "#0e3d7e"])
WIDTH = 6.75                                      # ICML text width in inches
DRAWS, BLOCK, RANKS = 2000, 13, 13                # bootstrap draws, start dates per block (six weeks), rank bins

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"], "pdf.fonttype": 42,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.titlelocation": "left", "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#c2c2c2", "axes.linewidth": 0.7, "text.color": INK, "axes.labelcolor": MUTED,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.7, "ytick.major.width": 0.7, "grid.color": "#e7e7e7", "grid.linewidth": 0.6,
    "axes.axisbelow": True, "legend.frameon": False, "legend.handlelength": 1.6, "lines.linewidth": 1.5,
    "figure.constrained_layout.use": True,
})


# ---------------------------------------------------------------- numbers
def block_weights(n):
    """Weight of every start date in each bootstrap draw (circular blocks). [DRAWS, n]"""
    starts = np.random.default_rng(0).integers(0, n, size=(DRAWS, -(-n // BLOCK)))
    chosen = ((starts[..., None] + np.arange(BLOCK)) % n).reshape(DRAWS, -1)[:, :n]
    return np.stack([np.bincount(row, minlength=n) for row in chosen]).astype(np.float32) / n


def with_interval(statistic, *by_date):
    """statistic(mean over dates of each input): [value, low, high] with a 95% paired interval."""
    n = len(by_date[0])
    flat = [a.reshape(n, -1).astype(np.float32) for a in by_date]
    weights = block_weights(n)
    draws = statistic(*((weights @ a).reshape(DRAWS, *b.shape[1:]) for a, b in zip(flat, by_date)))
    value = statistic(*(b.mean(axis=0, keepdims=True) for b in by_date))[0]
    return np.stack([value, *np.percentile(draws, [2.5, 97.5], axis=0)])


def corrected_members(run, cfg, data, index):
    """All corrected members from the saved weights, as in train.py. [N, 51, 6, V, H, W] anomaly / scale"""
    import torch

    from train import Trainer

    if not torch.cuda.is_available():
        cfg["train"]["device"] = "cpu"
    saved = torch.load(run / "model.pt", map_location="cpu", weights_only=False)      # {first year: weights}
    saved = {year: w if isinstance(w, list) else [w] for year, w in saved.items()}    # older runs: one network, no list
    trainers = [Trainer(cfg, data, seed) for seed in range(len(next(iter(saved.values()))))]
    years = data.init[index].astype("datetime64[Y]").astype(int) + 1970
    parts = []
    for year in np.unique(years):
        weights = saved[max(y for y in saved if y <= year)]
        members = 0
        for trainer, state in zip(trainers, weights):
            trainer.model.load_state_dict(state)
            members = members + trainer.predict(index[years == year]) / len(trainers)
        parts.append(members.numpy())
    return np.concatenate(parts)


def compute(run, split):
    """Everything the figures need, reduced to the India cells."""
    from data import load_config, load_data, weekly
    from evaluate import Scorer, load_abc
    from experts import debias

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    cfg["splits"] = load_config()["splits"]
    data = load_data(cfg)
    index, cells, weights = data.split[split], data.india > 0, data.india[data.india > 0]
    targets, rain = data.targets, data.targets.index("tp")
    coords = xr.open_zarr(f"{cfg['paths']['cache']}/forecast.zarr")
    stored = np.load(run / "prediction.npz")
    pick = lambda field: field[..., cells].astype(np.float32)

    fields = {name: pick(weekly(data.forecasts[name][index])) for name in ("raw", "persistence", "climatology")}
    fields["abc"] = pick(load_abc(cfg, data, index))
    fields["ours"] = pick(stored["mean"][np.searchsorted(stored["index"], index)])
    truth = pick(weekly(data.truth[index]))
    seen = np.isfinite(truth).all(axis=(1, 2, 3))              # drop cases that are still running
    index, truth, fields = index[seen], truth[seen], {k: v[seen] for k, v in fields.items()}
    clim = fields["climatology"]
    out = {f"field_{k}": v for k, v in fields.items()}
    out |= {"truth": truth, "init": data.init[index].astype("datetime64[D]"), "targets": targets, "weights": weights,
            "cells": cells, "lat": coords.lat.values, "lon": coords.lon.values}

    # ---- scores by week: RMSE and ACC per start date, then averaged (as in evaluate.py)
    rmse = {k: np.sqrt((f - truth) ** 2 @ weights) for k, f in fields.items()}
    gain = lambda mine, other: 100 * (1 - mine / other)
    for k in ("ours", "persistence"):
        out[f"gain_{k}"] = with_interval(gain, rmse[k], rmse["abc"])                          # [3, 6, V]
    for k in ("raw", "abc", "ours"):
        fa, ta = fields[k] - clim, truth - clim
        acc = (fa * ta) @ weights / np.sqrt((fa**2 @ weights) * (ta**2 @ weights))
        out[f"skill_{k}"] = with_interval(gain, rmse[k], rmse["climatology"])
        out[f"acc_{k}"] = with_interval(lambda a: a, acc)

    # ---- gain over ABC per cell, from the RMSE over time of that cell
    square = {k: (fields[k] - truth) ** 2 for k in ("ours", "abc")}
    for g, weeks in enumerate(GROUPS.values()):
        cell_gain = lambda a, b: 100 * (1 - np.sqrt(a).mean(axis=1) / np.sqrt(b).mean(axis=1))
        out[f"cell_gain_{g}"] = with_interval(cell_gain, square["ours"][:, weeks], square["abc"][:, weeks])   # [3, V, cells]

    # ---- ensembles
    scale = data.scale[..., cells]
    deviation = data.deviation[index].cpu().numpy()[..., cells] * scale
    spread = Scorer(cfg, data).abc_spread()[:, :, None]
    if cfg["model"]["members"] == "none":
        ours = fields["ours"][:, None] + deviation             # a deterministic run keeps FuXi's spread
    else:
        ours = corrected_members(run, cfg, data, index)[..., cells] * scale + clim[:, None]
        difference = np.abs(ours.mean(axis=1) - fields["ours"]).max(axis=(0, 1, 3))
        print("members against prediction.npz, largest difference of the mean:", dict(zip(targets, difference.round(4))))
        if (difference > 0.02).any():
            raise ValueError("model.pt does not reproduce prediction.npz")
    ensembles = {"raw": fields["raw"][:, None] + deviation, "abc": fields["abc"][:, None] + spread * deviation, "ours": ours}
    rng = np.random.default_rng(0)
    for name, members in ensembles.items():
        members[:, :, :, rain] = members[:, :, :, rain].clip(min=0)
        count = members.shape[1]
        variance = members.var(axis=1, ddof=1) @ weights * (count + 1) / count
        error = (members.mean(axis=1) - truth) ** 2 @ weights
        out[f"ratio_{name}"] = with_interval(lambda v, e: np.sqrt(v / e), variance, error)    # [3, 6, V]
        # Rank of the observation; rain below 0.1 mm/day counts as dry and ties are broken at random.
        m, t = members.copy(), truth.copy()
        m[:, :, :, rain][m[:, :, :, rain] < 0.1] = 0
        t[:, :, rain][t[:, :, rain] < 0.1] = 0
        below, equal = (m < t[:, None]).sum(axis=1), (m == t[:, None]).sum(axis=1)
        rank = (below + rng.integers(0, equal + 1)) * RANKS // (count + 1)
        out[f"ranks_{name}"] = np.stack([((rank == r) @ weights).mean(axis=0) for r in range(RANKS)])     # [bins, 6, V]
        if name == "ours":
            anomaly = members @ weights - (clim @ weights)[:, None]
            out["india_band"] = np.percentile(anomaly, [5, 95], axis=1)                       # [2, N, 6, V]

    # ---- week-2 skill of debiased FuXi by year, as released and after skill matching (no final years)
    years = data.init.astype("datetime64[Y]").astype(int) + 1970
    shown = np.arange(2005, cfg["splits"]["recent"][1] + 1)
    raw = weekly(coords["mean"].sel(variable=targets).values)
    options, all_truth, all_clim = cfg["experts"], weekly(data.truth), weekly(data.clim)
    released = debias(raw, all_truth, data.init, 7, options["debias_years"], options["debias_margin"], options["shrink"])
    for name, forecast in (("released", released), ("matched", weekly(data.forecasts["debias"]))):
        mse = lambda f: (pick(f[:, 1]) - pick(all_truth[:, 1])) ** 2 @ weights                # [N, V]
        error, reference = mse(forecast), mse(all_clim)
        out[f"yearly_{name}"] = np.stack([1 - error[years == y].mean(axis=0) / reference[years == y].mean(axis=0) for y in shown])
    out["years"], out["trained_until"] = shown, cfg["data"]["fuxi_trained_until"]
    return out


# ---------------------------------------------------------------- drawing
def save(figure, name, title):
    """The PDF for the paper has no title: that belongs in the caption."""
    figure.savefig(f"figures/{name}.pdf", dpi=600, metadata={"CreationDate": None})
    figure.suptitle(title, x=0.01, ha="left", fontsize=9, fontweight="bold")
    figure.savefig(f"figures/{name}.png", dpi=300)
    plt.close(figure)


def signed(value, style="+.2f"):
    return f"{value:{style}}".replace("-", "\N{MINUS SIGN}")


def span(numbers):
    """[1, 2, 3, 6] -> "1-3, 6" """
    numbers = np.unique(numbers)
    groups = np.split(numbers, np.flatnonzero(np.diff(numbers) > 1) + 1)
    return ", ".join(f"{g[0]}-{g[-1]}" if len(g) > 1 else str(g[0]) for g in groups)


def verdict(low, high):
    """Which weeks are clearly better or worse, from their intervals."""
    parts = []
    if (low > 0).any():
        parts.append(f"better in week{'s' if (low > 0).sum() > 1 else ''} {span(WEEKS[low > 0])}")
    if (high < 0).any():
        parts.append(f"worse in week{'s' if (high < 0).sum() > 1 else ''} {span(WEEKS[high < 0])}")
    return "clearly " + ", ".join(parts) if parts else "no clear difference in any week"


def gain_by_week(d, period):
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.5))
    for v, (axis, name) in enumerate(zip(axes, d["targets"])):
        axis.axhline(0, color=AQUA, lw=1.5)
        for method, shift, marker in (("ours", -0.1, "o"), ("persistence", 0.1, "D")):
            value, low, high = d[f"gain_{method}"][:, :, v]
            axis.errorbar(WEEKS + shift, value, (value - low, high - value), fmt=marker, color=COLOURS[method], lw=1.2,
                          ms=4.5 if marker == "o" else 3.5, mfc=COLOURS[method] if marker == "o" else "white", label=LABELS[method])
        axis.annotate("ABC", (6.5, 0), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5)
        axis.set(title=f"{NAMES[name]}: ours {verdict(*d['gain_ours'][1:, :, v])}", xlabel="Lead week", xticks=WEEKS, xlim=(0.5, 6.5))
        axis.grid(axis="y")
    axes[0].set_ylabel("RMSE gain over ABC [%]")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "gain_by_week", f"RMSE gain over ABC with 95% intervals, India, {period}")


def skill_by_week(d, period):
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH, 4), sharex=True)
    for v, (row, name) in enumerate(zip(axes, d["targets"])):
        for axis, key, label in zip(row, ("skill", "acc"), ("RMSE skill over climatology [%]", "anomaly correlation")):
            axis.axhline(0, color=GRAY, lw=0.8)
            for method in ("raw", "abc", "ours"):
                value, low, high = d[f"{key}_{method}"][:, :, v]
                axis.fill_between(WEEKS, low, high, color=COLOURS[method], alpha=0.15, lw=0)
                axis.plot(WEEKS, value, color=COLOURS[method], marker="o", ms=3, label=LABELS[method])
            axis.set(title=f"{NAMES[name]}: {label}", xticks=WEEKS)
            axis.grid(axis="y")
    for axis in axes[1]:
        axis.set_xlabel("Lead week")
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(figure, "skill_by_week", f"Skill by lead week with 95% intervals, India, {period}")


def india_outline(d, tolerance=0.12):
    """State borders, thinned to `tolerance` degrees. Islands are left out: the grid has no cells there."""
    west, south = d["lon"][d["cells"].any(axis=0)].min() - 0.75, d["lat"][d["cells"].any(axis=1)].min() - 0.75
    rings = []
    for feature in json.loads(Path("data/source/india.geojson").read_text())["features"]:
        shape = feature["geometry"]
        for polygon in shape["coordinates"] if shape["type"] == "MultiPolygon" else [shape["coordinates"]]:
            points = np.array(polygon[0])[:, :2]
            islands = points[:, 0].max() < west or points[:, 1].max() < south or (points[:, 0].min() > 90 and points[:, 1].max() < 15)
            if islands or np.ptp(points, axis=0).max() < 0.4:
                continue
            step = np.round(points / tolerance)
            keep = np.r_[True, (np.diff(step, axis=0) != 0).any(axis=1)]
            rings.append(np.vstack([points[keep], points[:1]]))
    return Outline.make_compound_path(*(Outline(r, closed=True) for r in rings))


def cell_centres(d, outline):
    """One point per cell, in the middle of the part of the cell that lies in India (nan if hardly any). [cells, 2]"""
    offset = np.arange(-0.725, 0.75, 0.05)
    offset = np.stack(np.meshgrid(offset, offset), axis=-1).reshape(-1, 2)
    centres = []
    for row, column in np.argwhere(d["cells"]):
        points = np.array([d["lon"][column], d["lat"][row]]) + offset
        inside = points[outline.contains_points(points)]
        nearest = ((inside - inside.mean(axis=0)) ** 2).sum(axis=1).argmin() if len(inside) else None
        centres.append(inside[nearest] if len(inside) else (np.nan, np.nan))
    return np.array(centres)


def draw_map(axis, values, d, outline, title, cmap, bins, extend="both"):
    """One value per 1.5 degree cell, cut at the border of India. values: [cells]"""
    field = np.full(d["cells"].shape, np.nan)
    field[d["cells"]] = values
    axis.add_patch(PathPatch(outline, fc="white", ec=INK, lw=0.9, joinstyle="round", zorder=1))     # its inner half is covered by the cells
    norm = BoundaryNorm(bins, cmap.N, extend=extend)
    image = axis.pcolormesh(d["lon"], d["lat"], field, cmap=cmap, norm=norm, zorder=2, rasterized=True)
    image.set_clip_path(PathPatch(outline, transform=axis.transData))
    axis.add_patch(PathPatch(outline, fc="none", ec="#7d7d7d", lw=0.25, joinstyle="round", zorder=3))
    axis.set(xlim=(67.5, 97.8), ylim=(7.7, 37.5), aspect=1.08, xticks=[], yticks=[], title=title)
    axis.spines[:].set_visible(False)
    return image


def colour_bar(figure, image, axes, label, **options):
    bar = figure.colorbar(image, ax=axes, label=label, **{"shrink": 0.85, "aspect": 22, "pad": 0.02, **options},
                          format=lambda value, _: signed(value, "g"))
    bar.outline.set_visible(False)
    bar.ax.tick_params(size=0)


def bias_maps(d, period):
    outline, truth = india_outline(d), d["truth"]
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.8))
    for v, (row, name) in enumerate(zip(axes, d["targets"])):
        for axis, method in zip(row, ("raw", "abc", "ours")):
            bias = (d[f"field_{method}"] - truth)[:, :, v].mean(axis=(0, 1))
            title = f"{LABELS[method]}\nmean {signed(bias @ d['weights'])}, mean absolute {np.abs(bias) @ d['weights']:.2f}"
            image = draw_map(axis, bias, d, outline, title, BLUE_RED, np.array([-3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3]))
        colour_bar(figure, image, row, f"{NAMES[name]} bias [{UNITS[name]}], blue = too {'dry' if name == 'tp' else 'cold'}")
    save(figure, "bias_maps", f"Mean forecast minus ERA5, weeks 1-6, {period}")


def gain_maps(d, period):
    """The dots test every cell on its own, so about 5% of them would appear by chance."""
    outline, weights = india_outline(d), d["weights"]
    centres = cell_centres(d, outline)
    figure, axes = plt.subplots(2, 2, figsize=(WIDTH * 0.8, 5.4))
    for v, (row, name) in enumerate(zip(axes, d["targets"])):
        for g, (axis, weeks) in enumerate(zip(row, GROUPS)):
            value, low, high = d[f"cell_gain_{g}"][:, v]
            better, worse = low > 0, high < 0
            title = (f"{NAMES[name]}, {weeks}: mean {signed(value @ weights, "+.1f")}%\n"
                     f"dots: better on {100 * better @ weights:.0f}% of the area, worse on {100 * worse @ weights:.0f}%")
            image = draw_map(axis, value, d, outline, title, BLUE_RED.reversed(), np.array([-20, -15, -10, -5, -2, 2, 5, 10, 15, 20]))
            axis.scatter(*centres[better | worse].T, s=2.5, color=INK, lw=0, zorder=4)
    colour_bar(figure, image, axes, "RMSE gain over ABC [%], blue = our model is better", shrink=0.6, aspect=28)
    save(figure, "gain_maps", f"RMSE gain over ABC, {period} (dots: 95% interval excludes zero)")


def example(d, period):
    """The monsoon start whose week-2 rain error of our model is the median of all monsoon starts."""
    outline, rain, truth = india_outline(d), list(d["targets"]).index("tp"), d["truth"]
    season = np.flatnonzero(np.isin(d["init"].astype("datetime64[M]").astype(int) % 12 + 1, (6, 7, 8)))
    error = (d["field_ours"] - truth)[season, 1, rain] ** 2 @ d["weights"]
    case = season[np.argsort(error)[len(error) // 2]]
    figure, axes = plt.subplots(3, 4, figsize=(WIDTH, 5.4))
    for week, row in enumerate(axes):
        for axis, method in zip(row, ("truth", "raw", "abc", "ours")):
            field = truth if method == "truth" else d[f"field_{method}"]
            title = LABELS[method] if week == 0 else ""
            if method != "truth":
                rmse = np.sqrt((field - truth)[case, week, rain] ** 2 @ d["weights"])
                title += ("\n" if title else "") + f"RMSE {rmse:.1f} mm/day"
            elif week == 0:
                title += "\n"
            image = draw_map(axis, field[case, week, rain], d, outline, title, RAIN, np.array([0, 1, 2, 4, 6, 8, 12, 16, 20]), "max")
        row[0].set_ylabel(f"Week {week + 1}", color=INK)
    colour_bar(figure, image, axes, "Rainfall [mm/day]", shrink=0.6, aspect=28)
    save(figure, "example_rain", f"Rainfall forecast started {d['init'][case]}, the monsoon case with median week-2 error")


def time_series(d, period):
    """All-India mean anomalies of every start date, placed at the middle of the target week."""
    weights, clim = d["weights"], d["field_climatology"]
    mean = {k: (f - clim) @ weights for k, f in (("truth", d["truth"]), ("abc", d["field_abc"]), ("ours", d["field_ours"]))}
    gap = np.flatnonzero(np.diff(d["init"]) > np.timedelta64(60, "D")) + 1           # the dev years are not in one piece
    broken = lambda series: np.insert(series, gap, np.nan, axis=-1)
    figure, axes = plt.subplots(4, 1, figsize=(WIDTH, 6), sharex=True)
    panels = [(v, week) for v in range(len(d["targets"])) for week in (1, 2)]
    for axis, (v, week) in zip(axes, panels):
        name, day = d["targets"][v], d["init"] + np.timedelta64(7 * week + 4, "D")
        axis.axhline(0, color=GRAY, lw=0.6)
        line = np.insert(day, gap, day[gap])
        axis.fill_between(line, *broken(d["india_band"][:, :, week, v]), color=BLUE, alpha=0.18, lw=0, label="Our model, 5-95% of members")
        axis.plot(line, broken(mean["truth"][:, week, v]), color=INK, lw=1, label=LABELS["truth"])
        axis.plot(line, broken(mean["abc"][:, week, v]), color=AQUA, lw=1, label=LABELS["abc"])
        axis.plot(line, broken(mean["ours"][:, week, v]), color=BLUE, lw=1.2, label="Our model, mean")
        r = {k: np.corrcoef(mean[k][:, week, v], mean["truth"][:, week, v])[0, 1] for k in ("ours", "abc")}
        low, high = d["india_band"][:, :, week, v]
        inside = 100 * ((mean["truth"][:, week, v] >= low) & (mean["truth"][:, week, v] <= high)).mean()
        axis.set_title(f"{NAMES[name]}, week {week + 1}: correlation {r['ours']:.2f} (ours), {r['abc']:.2f} (ABC); "
                       f"{inside:.0f}% of observations in the band (ideal 90%)")
        axis.set(ylabel=f"Anomaly [{UNITS[name]}]", xlim=(day[0], day[-1]))
        axis.grid(axis="y")
    months = (1, 4, 7, 10) if len(np.unique(d["init"].astype("datetime64[Y]"))) < 4 else 1
    axes[-1].xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=months))
    axes[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b\n%Y"))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4, columnspacing=1.2)
    save(figure, "time_series", f"All-India mean anomalies, observed and forecast, {period}")


def ensemble(d, period):
    figure, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.9), width_ratios=(1.15, 1, 1))
    label = {**LABELS, "abc": "ABC, tuned spread"}
    position = (np.arange(RANKS) + 0.5) / RANKS
    for v, (row, name) in enumerate(zip(axes, d["targets"])):
        row[0].axhline(1, color=GRAY, lw=0.8, ls="--")
        for method in ("raw", "abc", "ours"):
            value, low, high = d[f"ratio_{method}"][:, :, v]
            row[0].fill_between(WEEKS, low, high, color=COLOURS[method], alpha=0.15, lw=0)
            row[0].plot(WEEKS, value, color=COLOURS[method], marker="o", ms=3, label=label[method])
            for axis, weeks in zip(row[1:], GROUPS.values()):
                height = d[f"ranks_{method}"][:, weeks, v].mean(axis=1) * RANKS
                axis.plot(position, height, color=COLOURS[method], marker="o", ms=2.5, lw=1.2)
        row[0].set(title=f"{NAMES[name]}: spread / error", xticks=WEEKS, ylim=(0, None))
        for axis, weeks in zip(row[1:], GROUPS):
            axis.axhline(1, color=GRAY, lw=0.8, ls="--")
            axis.set(title=f"Rank of ERA5, {weeks}", xlim=(0, 1), xticks=(0, 0.5, 1), yscale="log", yticks=(0.2, 0.5, 1, 2, 5),
                     yticklabels=("0.2", "0.5", "1", "2", "5"))
            axis.minorticks_off()
        for axis in row:
            axis.grid(axis="y")
        row[1].set_ylabel("Relative frequency")
        limits = min(a.get_ylim()[0] for a in row[1:]), max(a.get_ylim()[1] for a in row[1:])
        for axis in row[1:]:
            axis.set_ylim(limits)
    axes[1, 0].set_xlabel("Lead week")
    for axis in axes[1, 1:]:
        axis.set_xlabel("Rank among the members (0 = lowest)")
    handles, names = axes[0, 0].get_legend_handles_labels()
    figure.legend([*handles, plt.Line2D([], [], color=GRAY, lw=0.8, ls="--")], [*names, "Perfectly reliable"],
                  loc="outside lower center", ncols=4)
    save(figure, "ensemble", f"Reliability of the 51-member ensembles, India, {period}")


def training_year_skill(d, period):
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 2.6), sharey=True)
    years, last = d["years"], int(d["trained_until"])
    inside = years <= last
    for v, (axis, name) in enumerate(zip(axes, d["targets"])):
        axis.axvspan(years[0] - 0.5, last + 0.5, color="#f1f1f1", lw=0)
        axis.axhline(0, color=GRAY, lw=0.8)
        released, matched = d["yearly_released"][:, v], d["yearly_matched"][:, v]
        axis.plot(years, released, color=ORANGE, marker="o", ms=3, label="FuXi as released")
        axis.plot(years[inside], matched[inside], color=BLUE, marker="o", ms=3, label="After our skill matching")
        for part in (inside, ~inside):
            axis.hlines(released[part].mean(), years[part][0] - 0.4, years[part][-1] + 0.4, color=ORANGE, lw=0.8, ls=":")
        axis.set(title=f"{NAMES[name]}: mean {released[inside].mean():.2f} up to {last}, {released[~inside].mean():.2f} after",
                 xlim=(years[0] - 0.5, years[-1] + 0.5), ylim=(-0.12, 1), xticks=range(2005, years[-1] + 1, 5))
        axis.text(years[0] - 0.1, 0.92, "FuXi was trained on these years", color=MUTED, fontsize=7.5)
        axis.grid(axis="y")
    axes[0].set_ylabel("Skill over climatology\n(1 = perfect)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "training_year_skill", "Week-2 skill of debiased FuXi, year by year")


def ablations(d, period, final):
    """RMSE gain over ABC of the main variants, from their scores_dev.csv."""
    order = {
        "default_x5": "no yearly update", "default": "one network", "vit": "one network, ViT",
        "unet_only": "one network, no transformer", "cnn": "one network, plain CNN", "mean_only": "ensemble mean only",
        "daily": "daily input", "each_member": "every member on its own", "crps": "CRPS loss only",
        "no_matching": "no skill matching", "persistence": "no network: Persistence++", "raw_only": "from raw FuXi",
    }
    order = {final: "Final model"} | {n: text for n, text in order.items() if n != final}
    table = pd.concat([pd.read_csv(f"runs/{n}/scores_dev.csv").query("method == @n") for n in order if n != "persistence"])
    table = pd.concat([table, pd.read_csv(f"runs/{final}/scores_dev.csv").query("method in ('ABC', 'persistence')")])
    rmse = table.assign(late=table.week > 2).groupby(["method", "variable", "late"]).rmse.mean()
    figure, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.2), sharey=True)
    for axis, v in zip(axes, NAMES):
        axis.axvline(0, color=AQUA, lw=1.5)
        for late, colour, marker, label in ((False, INK, "o", "Weeks 1-2"), (True, GRAY, "s", "Weeks 3-6")):
            gain = [100 * (1 - rmse[n, v, late] / rmse["ABC", v, late]) for n in order]
            axis.vlines(gain[0], 0, len(order) - 1, color=colour, lw=0.7, ls=":")
            axis.plot(gain, range(len(order)), marker, ms=5, color=colour, mec="white", mew=0.6, label=label)
        axis.set(title=NAMES[v], xlabel="RMSE gain over ABC [%]", yticks=range(len(order)), yticklabels=order.values())
        axis.grid()
    axes[0].invert_yaxis()
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "ablations", "Ablations on the development years (dotted: final model, green line: ABC)")


FIGURES = (gain_by_week, skill_by_week, bias_maps, gain_maps, example, time_series, ensemble, training_year_skill, ablations)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--split", default="test", choices=["dev", "val", "recent", "test", "final"])
    parser.add_argument("--only", nargs="*", choices=[f.__name__ for f in FIGURES])
    parser.add_argument("--recompute", action="store_true")
    args = parser.parse_args()

    store = Path(f"data/figures-{args.run.name}-{args.split}.npz")
    if args.recompute or not store.exists():
        np.savez_compressed(store, **compute(args.run, args.split))
    numbers = dict(np.load(store))
    period = {"dev": "development", "val": "validation"}.get(args.split, args.split)
    period += f" years {span(numbers['init'].astype('datetime64[Y]').astype(int) + 1970)}"
    Path("figures").mkdir(exist_ok=True)
    for draw in FIGURES:
        if not args.only or draw.__name__ in args.only:
            draw(numbers, period, *([args.run.name] if draw is ablations else []))
            print("drew", draw.__name__, flush=True)
