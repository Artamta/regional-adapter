"""Slides-size figures of the final model on the test years. Run from the repository root:

    python figures/meeting/draw.py            all figures, PNG and PDF, in figures/meeting/
    python figures/meeting/draw.py maps_bias  one figure

Forecast fields come from data/meeting.npz (made once by numbers()), scores from the csv and md files of the runs.
"""

import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

import plots
from plots import BLUE, BLUE_RED, GRAY, INK, MUTED, ORANGE, RAIN, colour_bar, draw_map, india_outline, plt

PAPER, GREEN, PALE, RED = "#f7f8f6", "#00856b", "#8fbdf0", "#b0413e"
OUT, CACHE = Path("figures/meeting"), Path("data/meeting.npz")
GROUPS = ["Rain\nweeks 1-2", "Rain\nweeks 3-6", "Temperature\nweeks 1-2", "Temperature\nweeks 3-6"]
KEYS = [("tp", "W1-2"), ("tp", "W3-6"), ("t2m", "W1-2"), ("t2m", "W3-6")]
WEEKS = np.arange(1, 7)
plt.rcParams.update({"font.size": 18, "axes.titlesize": 20, "axes.labelsize": 18, "legend.fontsize": 18, "xtick.labelsize": 18,
                     "ytick.labelsize": 18, "lines.linewidth": 3.5, "figure.facecolor": PAPER, "axes.facecolor": PAPER,
                     "savefig.facecolor": PAPER, "axes.titlepad": 12, "axes.linewidth": 1.2, "grid.linewidth": 1.2,
                     "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK})


def numbers():
    """Weekly fields of raw FuXi, ABC_strong and the final model on the test years, India cells only."""
    import xarray as xr

    import calibrate
    from data import load_config, load_data, weekly
    from evaluate import strong_abc

    cfg = load_config()
    data = load_data(cfg)
    index, cells, weights = data.split["test"], data.india > 0, data.india[data.india > 0]
    pick = lambda field: field[..., cells].astype(np.float32)
    stored = np.load("runs/final_test/prediction.npz")
    fields = {"raw": pick(weekly(data.forecasts["raw"][index])), "clim": pick(weekly(data.clim[index])),
              "ours": pick(stored["mean"][np.searchsorted(stored["index"], index)]),
              "abc": pick(strong_abc(cfg, data, "test")[calibrate.cases_for("test", data)[1]])}
    truth, out = pick(weekly(data.truth[index])), {}
    rmse = {k: np.sqrt((f - truth) ** 2 @ weights) for k, f in fields.items()}
    for k in ("raw", "abc", "ours"):
        a, b = fields[k] - fields["clim"], truth - fields["clim"]
        out["skill_" + k] = plots.with_interval(lambda x, y: 100 * (1 - x / y), rmse[k], rmse["clim"])
        out["acc_" + k] = plots.with_interval(lambda x: x, (a * b) @ weights / np.sqrt((a**2 @ weights) * (b**2 @ weights)))
    grid = xr.open_zarr(f"{cfg['paths']['cache']}/forecast.zarr")
    np.savez(CACHE, truth=truth, init=data.init[index].astype("datetime64[D]"), targets=data.targets, weights=weights, cells=cells,
             lat=grid.lat.values, lon=grid.lon.values, **out, **{f"field_{k}": v for k, v in fields.items()})


def canvas(width, height, rows=1, columns=1, **options):
    """A figure of width x height slide pixels."""
    return plt.subplots(rows, columns, figsize=(width / 100, height / 100), **options)


def save(figure, name):
    figure.savefig(OUT / f"{name}.png", dpi=200)
    figure.savefig(OUT / f"{name}.pdf", dpi=300, metadata={"CreationDate": None})
    plt.close(figure)


def number(value, digits=1):
    text = f"{value:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "\N{MINUS SIGN}")


def skill_by_week(d):
    figure, axes = canvas(1664, 590, 1, 2)
    for v, (axis, title) in enumerate(zip(axes, ("Rainfall", "2 m temperature"))):
        axis.axhline(0, color=GRAY, lw=2)
        for k, colour, label in (("raw", ORANGE, "Raw FuXi"), ("abc", GREEN, "Improved ABC"), ("ours", BLUE, "Our model")):
            value, low, high = d["skill_" + k][:, :, v]
            axis.fill_between(WEEKS, low, high, color=colour, alpha=0.13, lw=0)
            axis.plot(WEEKS, value, color=colour, marker="o", ms=9, label=label, ls="--" if k == "abc" else "-")
        axis.set(title=title, xticks=WEEKS, xlim=(0.8, 6.2), xlabel="Forecast week", ylim=(-46, 66))
        axis.grid(axis="y")
    axes[0].set_ylabel("RMSE skill (%)\n0 = climatology")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3)
    save(figure, "skill_by_week")


def maps_bias(d):
    outline = india_outline(d)
    figure, axes = canvas(1040, 680, 2, 3)
    for v, (row, unit, bad) in enumerate(zip(axes, ("mm/day", "K"), ("too dry", "too cold"))):
        for axis, k, label in zip(row, ("raw", "abc", "ours"), ("Raw FuXi", "Improved ABC", "Our model")):
            bias = (d[f"field_{k}"] - d["truth"])[:, :, v].mean(axis=(0, 1))
            image = draw_map(axis, bias, d, outline, "", BLUE_RED, np.array([-3, -2, -1, -0.5, -0.25, 0.25, 0.5, 1, 2, 3]))
            if v == 0:
                axis.set_title(label, loc="center")
            axis.text(0.98, 0.03, f"{np.abs(bias) @ d['weights']:.2f}", transform=axis.transAxes, ha="right", weight="bold")
        colour_bar(figure, image, row, f"{('Rain', 'Temperature')[v]} [{unit}]\nblue = {bad}")
    save(figure, "maps_bias")


def maps_skill(d):
    outline, parts = india_outline(d), [("Week 1", slice(0, 1)), ("Week 2", slice(1, 2)), ("Weeks 3-4", slice(2, 4)), ("Weeks 5-6", slice(4, 6))]
    figure, axes = canvas(1664, 640, 2, 4)
    for v, (row, name) in enumerate(zip(axes, ("Rain", "Temperature"))):
        for axis, (label, weeks) in zip(row, parts):
            square = lambda k: ((d[f"field_{k}"] - d["truth"])[:, weeks, v] ** 2).mean(axis=(0, 1))
            skill = 100 * (1 - np.sqrt(square("ours") / square("clim")))
            image = draw_map(axis, skill, d, outline, "", BLUE_RED.reversed(), np.array([-40, -30, -20, -10, -5, 5, 10, 20, 30, 40]))
            if v == 0:
                axis.set_title(label, loc="center")
            axis.text(0.98, 0.03, f"{100 * (skill > 0) @ d['weights']:.0f}%", transform=axis.transAxes, ha="right", fontsize=17)
        row[0].set_ylabel(name, fontsize=20)
    colour_bar(figure, image, axes, "RMSE skill over climatology (%)\nblue = better, gray = within 5%", shrink=0.8)
    save(figure, "maps_skill")


def example(d):
    """The monsoon start whose week-2 rain error of our model is the median of all monsoon starts."""
    outline, truth, season = india_outline(d), d["truth"], np.flatnonzero(np.isin(d["init"].astype("datetime64[M]").astype(int) % 12 + 1, (6, 7, 8)))
    error = (d["field_ours"] - truth)[season, 1, 0] ** 2 @ d["weights"]
    case = season[np.argsort(error)[len(error) // 2]]
    figure, axes = canvas(1664, 640, 2, 4)
    for week, row in enumerate(axes):
        for axis, k, label in zip(row, ("truth", "raw", "abc", "ours"), ("Observed (ERA5)", "Raw FuXi", "Improved ABC", "Our model")):
            field = truth if k == "truth" else d[f"field_{k}"]
            image = draw_map(axis, field[case, week, 0], d, outline, "", RAIN, np.array([0, 1, 2, 4, 6, 8, 12, 16, 20]), "max")
            if week == 0:
                axis.set_title(label, loc="center")
            if k != "truth":
                axis.text(0.98, 0.03, f"RMSE {np.sqrt((field - truth)[case, week, 0] ** 2 @ d['weights']):.1f}", transform=axis.transAxes, ha="right", fontsize=17)
        row[0].set_ylabel(f"Week {week + 1}", fontsize=20)
    colour_bar(figure, image, axes, "Rainfall [mm/day]", shrink=0.8)
    save(figure, "example")
    print("example start date", d["init"][case])


def ablations(_):
    """Change against the same model without the change, mean of the four variable/week groups, development years."""
    pairs = [("Full final model", "base", "final"), ("Smooth the experts", "base", "smooth"), ("Learned map shift", "base", "displacement"),
             ("ACC term in the loss", "smooth", "smooth_acc"), ("Neural operator instead of U-Net", "smooth_acc", "smooth_acc_fno"),
             ("Same model, new seeds", "base", "base_b"), ("Remove all winds", "base", "no_wind"), ("Add vorticity, divergence, shear", "base", "wind_features"),
             ("Transformer instead of U-Net", "default", "vit"), ("Daily input", "default", "daily"),
             ("Plain CNN instead of U-Net", "default", "cnn"), ("Correct every member separately", "default", "each_member")]

    def scores(run):
        table = pd.read_csv(f"runs/{run}/scores_dev.csv").query("method == @run").set_index(["variable", "week"])
        mean = lambda column: np.array([table.loc[v, column].reindex(w).mean() for v in ("tp", "t2m") for w in ([1, 2], [3, 4, 5, 6])])
        return mean("rmse"), mean("acc")

    change = np.array([[(100 * (1 - scores(new)[0] / scores(old)[0])).mean(), (100 * (scores(new)[1] - scores(old)[1])).mean()] for _, old, new in pairs])
    figure, axes = canvas(1664, 620, 1, 2, sharey=True)
    place = np.arange(len(pairs))[::-1]
    for j, (axis, title) in enumerate(zip(axes, ("Lower RMSE (%)", "Higher ACC (points)"))):
        axis.axvspan(-0.25, 0.25, color="#e3e6e4", lw=0)
        axis.barh(place, change[:, j], height=0.62, color=[BLUE if x > 0.25 else RED if x < -0.25 else GRAY for x in change[:, j]])
        for y, x in zip(place, change[:, j]):
            axis.text(x + (0.06 if x >= 0 else -0.06), y, number(x), va="center", ha="left" if x >= 0 else "right", fontsize=17)
        axis.set(title=title, xlim=(-1.75, 2.6), yticks=place, yticklabels=[p[0] for p in pairs])
        axis.tick_params(axis="y", length=0)
        axis.spines["left"].set_visible(False)
    print(pd.DataFrame(change, index=[p[0] for p in pairs], columns=["rmse", "acc"]).round(2))
    save(figure, "ablations")


def interval_dots(axis, rows, labels, series, digits=1):
    """series: (label, colour, filled, values [rows, 3]) drawn side by side with 95% intervals."""
    axis.axhline(0, color=GRAY, lw=2)
    for s, (label, colour, filled, values) in enumerate(series):
        x = np.arange(rows) + (s - (len(series) - 1) / 2) * 0.3
        axis.errorbar(x, values[:, 0], yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]], fmt="o", ms=13, color=colour,
                      mfc=colour if filled else PAPER, mew=3, elinewidth=3, capsize=0, label=label)
        for a, b in zip(x, values):
            axis.text(a, b[2], number(b[0], digits), ha="center", va="bottom", fontsize=17, weight="bold" if b[1] * b[2] > 0 else "normal")
    axis.set(xticks=range(rows), xticklabels=labels, xlim=(-0.5, rows - 0.5))
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y")


def dev_and_test(_):
    read = lambda path, metric, scale: (pd.read_csv(path).set_index(["metric", "variable", "weeks"]).loc[[(metric, *k) for k in KEYS], ["gain", "low", "high"]] * scale).values
    figure, axes = canvas(1664, 590, 1, 2)
    for axis, metric, scale, title in zip(axes, ("acc", "rmse"), (100, 1), ("ACC gain over improved ABC (points)", "RMSE gain over improved ABC (%)")):
        interval_dots(axis, 4, [g.replace("Temperature", "Temp.") for g in GROUPS],
                      [("Development years (used to choose the model)", PALE, False, read("runs/final/intervals_dev.csv", metric, scale)),
                       ("Test years 2019-2021 (scored after freezing the model)", BLUE, True, read("runs/final_test/intervals_test.csv", metric, scale))])
        axis.set(title=title, ylim=(-6.5, 12), yticks=range(-6, 13, 3))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "dev_and_test")


def training_years(_):
    d = np.load("data/figures-updated_x5-test.npz")
    figure, axes = canvas(1664, 580, 1, 2, sharey=True)
    years, last = d["years"], int(d["trained_until"])
    for v, (axis, title) in enumerate(zip(axes, ("Rainfall", "2 m temperature"))):
        skill, seen = d["yearly_released"][:, v], years <= last
        axis.axvspan(years[0] - 0.5, last + 0.5, color="#e3e6e4", lw=0)
        axis.axhline(0, color=GRAY, lw=2)
        axis.plot(years, skill, color=ORANGE, marker="o", ms=9)
        for part, side in ((seen, "in FuXi training"), (~seen, "new to FuXi")):
            mean, x = skill[part].mean(), years[part]
            axis.hlines(mean, x[0] - 0.4, x[-1] + 0.4, color=INK, lw=2, ls=":")
            axis.text(x.mean(), 1.0 if v == 1 else 0.93, f"{side}: {mean:.2f}", ha="center", va="top", weight="bold")
            print(title, side, round(float(mean), 3))
        axis.set(title=title, xlim=(years[0] - 0.5, years[-1] + 0.5), ylim=(-0.1, 1.04), xticks=range(2005, years[-1] + 1, 5), xlabel="Year of the forecast")
        axis.grid(axis="y")
    axes[0].set_ylabel("Week-2 skill over climatology\n(1 = perfect)")
    save(figure, "training_years")


def unseen_years(_):
    lines = [l.split("|")[1:-1] for l in Path("results_leak_test.md").read_text().splitlines() if "unseen |" in l]
    values = np.array([[[float(x) for x in re.findall(r"[+-]?\d+\.\d+", cell)[:3]] for cell in line[2:]] for line in lines])       # [forecast, group, 3]
    figure, axis = canvas(1664, 590)
    names = {"climatology (no FuXi)": ("Climatology (control, no FuXi)", GRAY), "debiased FuXi": ("Debiased FuXi", ORANGE), "ABC": ("ABC", GREEN), "our model": ("Our model", BLUE)}
    axis.axhline(0, color=GRAY, lw=2)
    for s, (line, value) in enumerate(zip(lines, values)):
        label, colour = names[line[0].strip()]
        x = np.arange(4) + (s - 1.5) * 0.19
        axis.errorbar(x, value[:, 0], yerr=[value[:, 0] - value[:, 1], value[:, 2] - value[:, 0]], fmt="o", ms=13, color=colour, elinewidth=3, label=label)
        for a, b in zip(x, value):
            axis.text(a, b[2] + 0.08, number(b[0]), ha="center", va="bottom", fontsize=17, weight="bold" if b[1] * b[2] > 0 else "normal")
    axis.set(xticks=range(4), xticklabels=GROUPS, xlim=(-0.5, 3.5), ylim=(-1.2, 4.7), ylabel="CRPS gain (%)")
    axis.tick_params(axis="x", length=0)
    axis.grid(axis="y")
    figure.legend(loc="outside lower center", ncols=4, handletextpad=0.4, columnspacing=1.6)
    save(figure, "unseen_years")


def extremes(_):
    events = [("hot", "Hot"), ("cold", "Cold"), ("dry", "Dry"), ("heavy rain", "Heavy rain")]
    read = lambda path, weeks: pd.read_csv(path).query("method == 'errors+network' and weeks == @weeks").set_index("event").loc[[e[0] for e in events], ["gain", "low", "high"]].values
    figure, axes = canvas(1664, 590, 1, 2, sharey=True)
    for axis, weeks in zip(axes, ("W1-2", "W3-6")):
        interval_dots(axis, 4, [e[1] for e in events], [("Development years (used to choose the model)", PALE, False, read("runs/final/events_dev.csv", weeks)),
                                                         ("Test years 2019-2021 (scored after freezing the model)", BLUE, True, read("runs/final_test/events_test.csv", weeks))])
        axis.set(title=weeks.replace("W", "Weeks "), ylim=(-5, 15.5), yticks=range(-5, 16, 5))
    axes[0].set_ylabel("Brier score gain\nover improved ABC (%)")
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2)
    save(figure, "extremes")


METHODS = [("raw", ORANGE, "Raw FuXi"), ("abc", GREEN, "Improved ABC"), ("ours", BLUE, "Our model")]
DRY_WET = LinearSegmentedColormap.from_list("dry_wet", ["#5c3305", "#b87a2b", "#e6cfa3", "#efefef", "#9ed3cd", "#2a8f88", "#04433c"])
DAY = np.timedelta64(1, "D")


def day(date, style="%-d %b %Y"):
    return pd.Timestamp(date).strftime(style)


def pattern(field, case, week, v, d):
    """Anomaly correlation of one forecast map with the observed one, as in evaluate.py."""
    a, b = (field - d["field_clim"])[case, week, v], (d["truth"] - d["field_clim"])[case, week, v]
    return (a * b) @ d["weights"] / np.sqrt((a**2 @ d["weights"]) * (b**2 @ d["weights"]))


def scores_by_week(d):
    """ACC, RMSE and mean absolute bias of each week, and the same numbers as a table."""
    weights, truth, table = d["weights"], d["truth"], []
    figure, axes = canvas(1664, 740, 2, 3, sharex=True)
    for v, (row, name, unit) in enumerate(zip(axes, ("Rainfall", "2 m temperature"), ("mm/day", "K"))):
        for k, colour, label in [("clim", GRAY, "Climatology"), *METHODS]:
            error = d[f"field_{k}"][:, :, v] - truth[:, :, v]
            acc = d[f"acc_{k}"][0, :, v] if k != "clim" else np.full(6, np.nan)
            rmse, bias = np.sqrt(error**2 @ weights).mean(axis=0), np.abs(error.mean(axis=0)) @ weights
            style = dict(color=colour, marker="o" if k != "clim" else None, ms=8, ls="--" if k == "abc" else "-", label=label, zorder=2 + (k == "ours"))
            for axis, value in zip(row, (acc, rmse, bias)):
                axis.plot(WEEKS, value, **style)
            table += [{"variable": d["targets"][v], "forecast": label, "week": w + 1, "acc": acc[w], "rmse": rmse[w],
                       "mean_absolute_bias": bias[w], "all_india_bias": (error @ weights).mean(axis=0)[w]} for w in range(6)]
        for axis, title in zip(row, ("ACC", f"RMSE [{unit}]", f"Mean absolute bias [{unit}]")):
            axis.set(xticks=WEEKS, xlim=(0.8, 6.2), title=title, ylim=(0, 1.08 * axis.dataLim.y1))
            axis.grid(axis="y")
        row[0].set_ylabel(name, fontsize=20)
        row[0].set_ylim(0, 1)
    for axis in axes[1]:
        axis.set_xlabel("Forecast week")
    figure.legend(*axes[0, 1].get_legend_handles_labels(), loc="outside lower center", ncols=4, handlelength=3)
    save(figure, "scores_by_week")
    pd.DataFrame(table).to_csv(OUT / "scores_by_week.csv", index=False, float_format="%.3f")


def series(d, v, weeks, name, anomaly):
    """All-India weekly means of every forecast, placed at the middle of the target week."""
    ground = d["field_clim"] if anomaly else 0 * d["truth"]
    mean = {k: ((d["truth"] if k == "truth" else d[f"field_{k}"]) - ground)[:, :, v] @ d["weights"] for k in ("truth", "clim", "raw", "abc", "ours")}
    figure, axes = canvas(1664, 740, len(weeks), 1, sharex=True, sharey=True)
    for axis, week in zip(axes, weeks):
        x = d["init"] + (7 * week - 3) * DAY
        observed = mean["truth"][:, week - 1]
        axis.fill_between(x, mean["clim"][:, week - 1], observed, color="#d5d9d7", lw=0, label="Gap to climatology")
        axis.plot(x, observed, color=INK, lw=2.2, label="ERA5 (observed)")
        axis.plot(x, mean["raw"][:, week - 1], color=ORANGE, lw=1.8, label="Raw FuXi")
        axis.plot(x, mean["ours"][:, week - 1], color=BLUE, lw=2.6, label="Our model")
        r = {k: np.sqrt(((mean[k] - mean["truth"])[:, week - 1] ** 2).mean()) for k in ("raw", "abc", "ours")}
        axis.set_title(f"Forecast week {week}", fontsize=18, pad=6)
        axis.set_title(f"RMSE of the all-India mean: raw {r['raw']:.2f}, ABC {r['abc']:.2f}, ours {r['ours']:.2f} {('mm/day', 'K')[v]}",
                       loc="right", fontsize=16, pad=6, color="#46505c")
        axis.set(xlim=(np.datetime64("2019-01-01"), np.datetime64("2022-02-01")))
        axis.grid(axis="y")
    figure.supylabel(("All-India rainfall [mm/day]", "All-India temperature anomaly [K]")[v], fontsize=18)
    axes[-1].xaxis.set_major_locator(plots.matplotlib.dates.MonthLocator(bymonth=(1, 4, 7, 10)))
    axes[-1].xaxis.set_major_formatter(plots.matplotlib.dates.DateFormatter("%b %Y"))
    axes[-1].tick_params(axis="x", labelsize=16)
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(figure, name)


def series_rain(d):
    series(d, 0, (1, 2, 4), "series_rain", anomaly=False)


def series_temperature(d):
    series(d, 1, (1, 2, 4), "series_temperature", anomaly=True)


def monsoon_spells(d):
    """Wet and dry spells of the three monsoons: weekly rain anomaly, observed and forecast."""
    mean = {k: ((d["truth"] if k == "truth" else d[f"field_{k}"]) - d["field_clim"])[:, :, 0] @ d["weights"] for k in ("truth", "raw", "ours")}
    figure, axes = canvas(1664, 740, 3, 3, sharey=True)
    for week, row in enumerate(axes):
        middle = d["init"] + (7 * week + 4) * DAY
        for axis, year in zip(row, (2019, 2020, 2021)):
            part = (middle >= np.datetime64(f"{year}-06-01")) & (middle <= np.datetime64(f"{year}-09-30"))
            x, observed = middle[part], mean["truth"][part, week]
            axis.fill_between(x, 0, observed.clip(min=0), color="#7cc3bb", lw=0, label="Observed, wetter than normal")
            axis.fill_between(x, 0, observed.clip(max=0), color="#dcb877", lw=0, label="Observed, drier than normal")
            axis.axhline(0, color=INK, lw=1)
            for k, colour, label in (METHODS[0], METHODS[2]):
                axis.plot(x, mean[k][part, week], color=colour, lw=3, label=label)
            r = [np.corrcoef(mean[k][part, week], observed)[0, 1] for k in ("raw", "ours")]
            axis.text(0.02, 0.97, f"r = {number(r[1], 2).lstrip('+')} (raw {number(r[0], 2).lstrip('+')})", transform=axis.transAxes, va="top", fontsize=16)
            axis.set(xlim=(np.datetime64(f"{year}-06-01"), np.datetime64(f"{year}-09-30")), ylim=(-7, 9), yticks=(-5, 0, 5))
            axis.xaxis.set_major_locator(plots.matplotlib.dates.MonthLocator())
            axis.xaxis.set_major_formatter(plots.matplotlib.dates.DateFormatter("%b" if week == 2 else ""))
            axis.grid(axis="y")
            if week == 0:
                axis.set_title(f"Monsoon {year}", loc="center")
        row[0].set_ylabel(f"Week {week + 1}", fontsize=20)
    figure.supylabel("All-India rainfall anomaly [mm/day]", fontsize=18)
    figure.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncols=4)
    save(figure, "monsoon_spells")


def events(d):
    """The case studies, chosen from the observations only: the most extreme all-India weeks of the test years."""
    observed = (d["truth"] - d["field_clim"])[:, 0] @ d["weights"]                                 # week 1 of every start = every observed week
    month = (d["init"] + 4 * DAY).astype("datetime64[M]").astype(int) % 12 + 1
    traceable = np.isin(d["init"] - 21 * DAY, d["init"])                                            # forecasts exist 1 to 4 weeks ahead
    rules = [("dry", 0, -1, (6, 7, 8, 9)), ("wet", 0, 1, (6, 7, 8, 9)), ("hot", 1, 1, range(1, 13)), ("cold", 1, -1, (12, 1, 2)), ("missed", 1, -1, range(1, 13))]
    return {name: (v, np.where(np.isin(month, months) & traceable, sign * observed[:, v], -np.inf).argmax()) for name, v, sign, months in rules}


def case(d, name):
    """One observed week and the forecasts of it from one to four weeks ahead. Number: map correlation (ACC)."""
    v, first = events(d)[name]
    outline, start, clim = india_outline(d), d["init"][first] + DAY, d["field_clim"]
    cmap, bins = ((DRY_WET, np.array([-16, -8, -4, -2, -1, 1, 2, 4, 8, 16])), (BLUE_RED, np.array([-6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6])))[v]
    figure = plt.figure(figsize=(16.64, 7.4))
    left, right = figure.subfigures(1, 2, width_ratios=(1, 1.95))
    observed, grid = left.subplots(), right.subplots(3, 4)
    anomaly = (d["truth"] - clim)[first, 0, v]
    draw_map(observed, anomaly, d, outline, "", cmap, bins)
    observed.set_title(f"Observed (ERA5)\n{day(start, '%-d %b')} to {day(start + 6 * DAY)}", loc="center")
    observed.text(0.98, 0.05, f"all-India mean\n{number(anomaly @ d['weights'])} {('mm/day', 'K')[v]}", transform=observed.transAxes, ha="right", fontsize=18)
    for week in range(4):
        source = np.flatnonzero(d["init"] == d["init"][first] - 7 * week * DAY)[0]
        assert np.allclose(d["truth"][source, week, v], d["truth"][first, 0, v], atol=1e-3)         # the same observed week
        for axis, (k, _, label) in zip(grid[:, week], METHODS):
            image = draw_map(axis, (d[f"field_{k}"] - clim)[source, week, v], d, outline, "", cmap, bins)
            axis.text(0.99, 0.04, number(pattern(d[f"field_{k}"], source, week, v, d), 2).lstrip("+"), transform=axis.transAxes, ha="right", fontsize=17)
            if week == 0:
                axis.set_ylabel(label, fontsize=18)
        grid[0, week].set_title(f"{week + 1} week{'s' * (week > 0)} ahead\nstarted {day(d['init'][source], '%-d %b')}", loc="center", fontsize=17)
    colour_bar(right, image, grid, ("Rainfall anomaly [mm/day]", "Temperature anomaly [K]")[v], shrink=0.8, aspect=30)
    save(figure, f"case_{name}")
    print(name, day(start), "to", day(start + 6 * DAY), "all-India anomaly", round(float(anomaly @ d["weights"]), 2))


def case_dry(d):
    case(d, "dry")


def case_wet(d):
    case(d, "wet")


def case_hot(d):
    case(d, "hot")


def case_cold(d):
    case(d, "cold")


def case_missed(d):
    case(d, "missed")


def cover(d):
    """Observed mean rain of the test years."""
    figure, axis = canvas(760, 800)
    draw_map(axis, d["truth"][:, :, 0].mean(axis=(0, 1)), d, india_outline(d), "", RAIN, np.array([0, 1, 2, 3, 4, 5, 6, 8, 10]), "max")
    save(figure, "cover")


if __name__ == "__main__":
    if not CACHE.exists():
        numbers()
    fields = dict(np.load(CACHE))
    drawings = [skill_by_week, maps_bias, maps_skill, example, ablations, dev_and_test, training_years, unseen_years, extremes, cover,
                scores_by_week, series_rain, series_temperature, monsoon_spells, case_dry, case_wet, case_hot, case_cold, case_missed]
    for draw in drawings:
        if len(sys.argv) == 1 or draw.__name__ in sys.argv[1:]:
            draw(fields)
