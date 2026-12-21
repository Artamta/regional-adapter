"""Score forecasts on weekly means over India.

    python evaluate.py --split dev      all runs in one table -> results_dev.md
    python evaluate.py --split test     only for the final model
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from calibrate import calibrated_crps, cases_for
from data import load_config, load_data, weekly

UNITS = {"tp": "mm/day", "t2m": "K"}
METRICS = ["rmse", "crps", "cell_bias", "acc"]


def load_abc(cfg, data, index):
    """The full ABC baseline on our grid (NaN outside India). [len(index), 6, V, H, W]"""
    field = np.full((len(index), 6, *data.truth.shape[2:]), np.nan, np.float32)
    for v, name in enumerate(data.targets):
        for week in range(6):
            stored = np.load(Path(cfg["paths"]["abc_baseline"]) / f"india_era5_{name}_W{week + 1}.npz")
            values = stored["pred__abc"][index] / (7 if name == "tp" else 1)      # stored as mm/week
            field[:, week, v][:, stored["lat_index"], stored["lon_index"]] = values
    return field


def crps(members, truth):
    """Fair CRPS over the member axis 1, as in the baseline repository."""
    count = members.shape[1]
    rank = (2 * np.arange(count) - count + 1).reshape(1, -1, *[1] * (truth.ndim - 1)).astype(np.float32)
    members = np.sort(members, axis=1)
    error = np.abs(members - truth[:, None]).mean(axis=1)
    return error - (rank * members).sum(axis=1) / (count * (count - 1))


def score(forecast, crps_field, truth, clim, weights, targets):
    """One row per variable and week. All inputs [N, 6, V, cells].

    rmse, bias, acc, crps  computed over India for each start date, then averaged
    cell_bias              size of the time-mean error of a cell, averaged over cells
    """
    rows = []
    for v, name in enumerate(targets):
        for week in range(6):
            seen = np.isfinite(truth[:, week, v]).all(axis=1)
            f, t, c = (a[seen, week, v] for a in (forecast, truth, clim))
            error, fa, ta = f - t, f - c, t - c
            norm = np.sqrt((fa**2 @ weights) * (ta**2 @ weights))
            rows.append({
                "variable": name, "week": week + 1, "n": int(seen.sum()),
                "rmse": np.sqrt(error**2 @ weights).mean(), "bias": (error @ weights).mean(),
                "cell_bias": np.abs(error.mean(axis=0)) @ weights,
                # climatology has no anomaly, so its acc is undefined
                "acc": np.mean((fa * ta) @ weights / norm) if norm.min() > 1e-9 else np.nan,
                "crps": np.nan if crps_field is None else (crps_field[seen, week, v] @ weights).mean(),
            })
    return pd.DataFrame(rows)


def run_config(run):
    """Settings of a saved run, but scored with the present splits: older runs were saved when
    the final years still counted as development years, and must not be scored on them.
    The years a run was trained and stopped on stay its own. Settings that did not exist yet
    get their present default."""
    now, saved = load_config(), yaml.safe_load((run / "config.yaml").read_text())
    cfg = {key: {**value, **saved.get(key, {})} if isinstance(value, dict) else saved.get(key, value)
           for key, value in now.items()}
    own = {name: saved["splits"][name] for name in ("train", "val")}
    return {**cfg, "splits": {**now["splits"], **own}}


class Scorer:
    """Scores predictions; keeps the scores of raw FuXi, the experts and ABC."""

    def __init__(self, cfg, data):
        self.cfg, self.data, self.references, self.spread = cfg, data, {}, None
        self.abc_crps = {}                           # split -> CRPS field of ABC_errors
        self.calibration = cfg.get("calibration") or load_config()["calibration"]     # older runs have none
        self.cells = data.india > 0

    def table(self, forecast, index, crps_field=None):
        """forecast, crps_field [len(index), 6, V, H, W] in physical units"""
        d, cells = self.data, self.cells
        pick = lambda a: None if a is None else a[..., cells]
        truth, clim = (pick(weekly(a[index])) for a in (d.truth, d.clim))
        return score(pick(forecast), pick(crps_field), truth, clim, d.india[cells], d.targets)

    def abc_spread(self):
        """Factor per week and variable that gives ABC its lowest validation CRPS. [6, V]"""
        if self.spread is None:
            d, index = self.data, self.data.split["val"]
            mean = load_abc(self.cfg, d, index)[..., self.cells]
            truth = weekly(d.truth[index])[..., self.cells]
            deviation = d.deviation[index].cpu().numpy()[..., self.cells] * d.scale[..., self.cells]
            factors, scores = np.array([1, 1.5, 2, 2.5, 3, 4, 5, 7]), []
            for factor in factors:
                members = mean[:, None] + factor * deviation
                if "tp" in d.targets:
                    rain = d.targets.index("tp")
                    members[:, :, :, rain] = members[:, :, :, rain].clip(min=0)
                scores.append((crps(members.astype(np.float32), truth) @ d.india[self.cells]).mean(axis=0))
            self.spread = factors[np.argmin(scores, axis=0)]
        return self.spread

    def reference_table(self, split):
        """raw and ABC are also scored as ensembles: FuXi's members moved to their mean.
        ABC_calibrated also widens the spread by the best factor of the validation years.
        ABC_errors has its own past errors as members, as our calibrated runs (calibrate.py)."""
        if split not in self.references:
            d, index, tables = self.data, self.data.split[split], []
            methods = {name: weekly(field[index]) for name, field in d.forecasts.items()}
            methods["ABC"] = load_abc(self.cfg, d, index)
            deviation = d.deviation[index].cpu().numpy()[..., self.cells] * d.scale[..., self.cells]
            truth = weekly(d.truth[index])
            methods["ABC_calibrated"] = methods["ABC"]
            for name, field in methods.items():
                crps_field = None
                if name in ("raw", "ABC", "ABC_calibrated"):
                    spread = self.abc_spread()[:, :, None] if name == "ABC_calibrated" else 1
                    members = field[:, None][..., self.cells] + spread * deviation
                    if "tp" in d.targets:
                        rain = d.targets.index("tp")
                        members[:, :, :, rain] = members[:, :, :, rain].clip(min=0)
                    crps_field = np.full_like(field, np.nan)
                    crps_field[..., self.cells] = crps(members.astype(np.float32), truth[..., self.cells])
                tables.append(self.table(field, index, crps_field).assign(method=name))
            tables.append(self.table(methods["ABC"], index, self.abc_errors(split)).assign(method="ABC_errors"))
            self.references[split] = pd.concat(tables)
        return self.references[split]

    def abc_errors(self, split):
        """CRPS field of ABC with its own past errors as members, the strongest reference."""
        if split not in self.abc_crps:
            mean = load_abc(self.cfg, self.data, cases_for(split, self.data)[0])
            options = {**self.calibration, "source": "errors"}
            self.abc_crps[split] = calibrated_crps(mean, split, self.data, options, self.cfg["train"]["device"])
        return self.abc_crps[split]

    def intervals(self, run, split, draws=2000, block=13):
        """Gain of a run over ABC (crps: over ABC_errors) with 95% intervals: circular block
        bootstrap over start dates (13 dates, about six weeks, per block), paired between the two.
        `years` counts the calendar years in which the run is better."""
        stored, d, index = np.load(run / "prediction.npz"), self.data, self.data.split[split]
        rows = np.searchsorted(stored["index"], index)
        weights, cells = d.india[self.cells], self.cells
        truth, clim = (weekly(a[index])[..., cells] for a in (d.truth, d.clim))
        by_date = {}                                 # metric -> (run, ABC), each [N, 6, V]
        for k, field in enumerate((stored["mean"][rows], load_abc(self.cfg, d, index))):
            f = field[..., cells]
            fa, ta = f - clim, truth - clim
            by_date.setdefault("rmse", []).append(np.sqrt((f - truth) ** 2 @ weights))
            by_date.setdefault("acc", []).append((fa * ta) @ weights / np.sqrt((fa**2 @ weights) * (ta**2 @ weights)))
        if "crps" in stored:
            by_date["crps"] = [field[..., cells] @ weights for field in (stored["crps"][rows], self.abc_errors(split))]
        year = d.init[index].astype("datetime64[Y]")
        rng, n = np.random.default_rng(0), len(index)
        starts = rng.integers(0, n, size=(draws, -(-n // block)))
        sample = ((starts[..., None] + np.arange(block)) % n).reshape(draws, -1)[:, :n]
        rows = []
        for metric, (mine, abc) in by_date.items():
            for v, name in enumerate(d.targets):
                for label, weeks in (("W1-2", slice(0, 2)), ("W3-6", slice(2, 6))):
                    a, b = (np.nanmean(x[:, weeks, v], axis=1) for x in (mine, abc))
                    if metric == "acc":
                        gain = lambda s: np.nanmean(a[s], -1) - np.nanmean(b[s], -1)
                    else:
                        gain = lambda s: 100 * (1 - np.nanmean(a[s], -1) / np.nanmean(b[s], -1))
                    low, high = np.percentile(gain(sample), [2.5, 97.5])
                    won = [gain(np.flatnonzero(year == y)) > 0 for y in np.unique(year)]
                    rows.append({"metric": metric, "variable": name, "weeks": label, "gain": gain(np.arange(n)),
                                 "low": low, "high": high, "years": f"{sum(won)}/{len(won)}"})
        return pd.DataFrame(rows)

    def score_run(self, run, split):
        """Score runs/<name>/prediction.npz on one split and save scores_<split>.csv."""
        stored = np.load(run / "prediction.npz")
        position = {n: i for i, n in enumerate(stored["index"])}
        index = self.data.split[split]
        rows = [position[n] for n in index]
        crps_field = stored["crps"][rows] if "crps" in stored else None
        table = self.table(stored["mean"][rows], index, crps_field).assign(method=run.name)
        table = pd.concat([self.reference_table(split), table])
        table.to_csv(run / f"scores_{split}.csv", index=False, float_format="%.5f")
        return table


def summary(split):
    """Change against ABC, averaged over weeks 1-2 and 3-6, of every scored run.

    `skill` is the mean of the RMSE gains of both variables and both groups of weeks.
    The reference rows come from the first run."""
    paths = sorted(Path("runs").glob(f"*/scores_{split}.csv"))
    rows = {}
    for number, path in enumerate(paths):
        table = pd.read_csv(path)
        table["weeks"] = np.where(table.week <= 2, "W1-2", "W3-6")
        mean = table.groupby(["method", "variable", "weeks"])[METRICS].mean()
        references = [m for m in table.method.unique() if m != path.parent.name] if number == 0 else []
        for method in (*references, path.parent.name):
            row = {}
            for metric in METRICS:
                for v in table.variable.unique():
                    for weeks in ("W1-2", "W3-6"):
                        mine, abc = mean.loc[(method, v, weeks), metric], mean.loc[("ABC", v, weeks), metric]
                        relative = metric in ("rmse", "crps")
                        row[f"{metric} {v} {weeks}"] = 100 * (1 - mine / abc) if relative else mine
            skill = np.mean([row[k] for k in row if k.startswith("rmse")])
            rows[method] = {"skill": skill, **row}
    table = pd.DataFrame(rows).T.sort_values("skill", ascending=False)
    text = f"# All runs, {split} years, India\n\nskill, rmse, crps: gain over ABC in %. cell_bias in mm/day or K.\n"
    groups = [["skill", *(c for c in table if c.startswith(("rmse", "crps")))], [c for c in table if c.startswith(("cell", "acc"))]]
    for columns, form in zip(groups, ("{:+.1f}", "{:.3f}")):
        text += "\n| method | " + " | ".join(columns) + " |\n|" + "---|" * (len(columns) + 1) + "\n"
        for name, row in table[columns].iterrows():
            text += f"| {name} | " + " | ".join(form.format(x) if np.isfinite(x) else "-" for x in row) + " |\n"
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="*", type=Path, help="runs to score first (training already scores dev)")
    parser.add_argument("--split", default="dev", choices=["dev", "val", "recent", "test", "final"])
    args = parser.parse_args()
    for run in args.runs:
        cfg = run_config(run)
        scorer = Scorer(cfg, load_data(cfg))
        scorer.score_run(run, args.split)
        table = scorer.intervals(run, args.split)
        table.to_csv(run / f"intervals_{args.split}.csv", index=False, float_format="%.4f")
        print(f"{run.name}: gain over ABC (rmse in %, acc absolute) and ABC_errors (crps in %), 95% interval\n{table.round(3).to_string(index=False)}\n")
    text = summary(args.split)
    Path(f"results_{args.split}.md").write_text(text)
    print(text)
