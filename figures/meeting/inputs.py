"""Does looking further around India, or at more variables, help? Development years 2017-18 and 2022-24.

    python figures/meeting/inputs.py [folder]      under a minute, default folder figures/single/10_box_and_variables/

Runs: groups input_box and input_variables of experiments.yaml, and their _again versions (other starting
weights). Bars are the mean of the two trainings, dots are each training. The 95% intervals cover the choice
of start dates only, so a gain is convincing when both dots are on the same side of zero as well.
"""

import sys
from pathlib import Path

import numpy as np

import single
from draw import BLUE, GRAY, GREEN, INK, ORANGE, PALE, WEEKS, plots, plt
from data import load_config, load_data, weekly

single.OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single/10_box_and_variables")
BOXES = [("see_cell", "Only the cell itself", GRAY), ("see_india", "Box around India", PALE),
         ("see_india_plus2", "India + 3 degrees", BLUE), ("see_all", "All we have: 0-39N, 60-99E", ORANGE)]
VARIABLES = [("vars_msl", "+ sea level pressure", PALE), ("vars_wind850", "+ 850 hPa wind", GREEN), ("see_all", "+ all seven others", ORANGE)]
NAMES = [("tp", "Rainfall"), ("t2m", "Temperature")]


def load():
    """RMSE and ACC of every run and of raw FuXi: {run: {seed: {metric: [start, week, variable]}}}"""
    d = load_data(load_config())
    index, cells = d.split["dev"], d.india > 0
    weights = d.india[cells]
    truth, clim, raw = (weekly(a[index])[..., cells] for a in (d.truth, d.clim, d.forecasts["raw"]))

    def scores(f):
        a, b = f - clim, truth - clim
        return {"rmse": np.sqrt((f - truth) ** 2 @ weights), "acc": (a * b) @ weights / np.sqrt((a**2 @ weights) * (b**2 @ weights))}

    result = {"raw": [scores(raw)]}
    for name in dict.fromkeys(k for k, *_ in BOXES + VARIABLES + [("vars_tp_t2m",)]):
        result[name] = []
        for run in (Path("runs") / name, Path("runs") / f"{name}_again"):
            if (run / "prediction.npz").exists():
                stored = np.load(run / "prediction.npz")
                result[name].append(scores(stored["mean"][np.searchsorted(stored["index"], index)][..., cells]))
    return result, list(d.targets), len(index)


def acc_by_box(s, v, name, dates):
    figure, axis = single.start(f"{name}: a larger box around India hardly changes the skill",
                                f"ACC, all India, {dates} forecasts in 2017-18 and 2022-24", (12, 6.5))
    methods = [("raw", "Raw FuXi", INK), *BOXES]
    for i, (k, label, colour) in enumerate(methods):
        y = np.mean([x["acc"][..., v].mean(axis=0) for x in s[k]], axis=0)
        axis.bar(WEEKS + 0.17 * (i - 2), y, width=0.155, color=colour, label=label)
    axis.set(xlabel="Forecast week", xticks=WEEKS, ylabel="ACC")
    axis.grid(axis="y")
    single.finish(figure, axis, f"box_acc_{name.lower()}", columns=5, fontsize=14)


def gain(s, k, reference, v):
    """How much lower the RMSE is than that of the reference, in %: [value, low, high] by week, and by seed."""
    a, b = (np.mean([x["rmse"][..., v] for x in s[name]], axis=0) for name in (k, reference))
    by_seed = [100 * (1 - x["rmse"][..., v].mean(axis=0) / y["rmse"][..., v].mean(axis=0)) for x, y in zip(s[k], s[reference])]
    return plots.with_interval(lambda x, y: 100 * (1 - x / y), a, b), by_seed


def gains(s, runs, reference, title, subtitle, name):
    """One figure per variable: RMSE gain over the reference with 95% intervals."""
    for key, v, label in s["pairs"]:
        figure, axis = single.start(title.format(label), subtitle, (12, 6.5))
        for i, (k, text, colour) in enumerate(runs):
            (y, low, high), by_seed = gain(s, k, reference, v)
            x = WEEKS + 0.25 * (i - (len(runs) - 1) / 2)
            axis.bar(x, y, width=0.23, color=colour, label=text)
            axis.errorbar(x, y, [y - low, high - y], fmt="none", color=INK, lw=1.3, capsize=4)
            for y_seed in by_seed:
                axis.plot(x, y_seed, "o", ms=8, color="white", mec=INK, mew=1.3, zorder=6)
            print(f"{key:4} {k:16} over {reference}: " + "  ".join(f"{a:+.1f} [{b:+.1f},{c:+.1f}]" for a, b, c in zip(y, low, high)),
                  "| by seed", *(" ".join(f"{a:+.1f}" for a in g) for g in by_seed), sep="  ")
        axis.axhline(0, color=INK, lw=1.5)
        axis.set(xlabel="Forecast week", xticks=WEEKS, ylabel="Lower RMSE [%]")
        axis.grid(axis="y")
        single.finish(figure, axis, f"{name}_{key}")


def main():
    s, targets, dates = load()
    s["pairs"] = [(k, targets.index(k), name) for k, name in NAMES]
    for key, v, name in s["pairs"]:
        acc_by_box(s, v, name, dates)
    note = f"All India, {dates} forecasts in 2017-18 and 2022-24, lines: 95% intervals, dots: two trainings"
    gains(s, BOXES[1:], "see_cell", "{}: gain from looking around instead of at one cell", note, "box_gain")
    gains(s, VARIABLES, "vars_tp_t2m", "{}: gain over using only rain and temperature", note, "variables_gain")


if __name__ == "__main__":
    main()
