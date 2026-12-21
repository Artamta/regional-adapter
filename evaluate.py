"""Score forecasts on weekly means over India.

    python evaluate.py --split dev      all runs in one table -> results_dev.md
    python evaluate.py --split test     only for the final model
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr
import yaml

from calibrate import calibrated_crps, cases_for, ensemble_crps, rescale
from data import load_config, load_data, read_abc, weekly
from experts import DAY, smooth

UNITS = {"tp": "mm/day", "t2m": "K"}
METRICS = ["rmse", "crps", "cell_bias", "acc"]
EVENTS = {"heavy rain": ("tp", 2, 1), "dry": ("tp", 0, -1), "hot": ("t2m", 2, 1), "cold": ("t2m", 0, -1)}
                                     # variable, its limit (percentile 10, 50 or 90), +1 above or -1 below


def load_abc(cfg, data, index):
    """The ABC baseline for start dates `index`, NaN outside India. [len(index), 6, V, H, W]"""
    return read_abc(cfg, data.targets, data.truth.shape[-2:], index)


def strong_abc(cfg, data, split, width=0.5):
    """ABC with every simple improvement we also use: lightly smoothed inside India and rescaled on
    its own finished forecasts. ABC as published is too close to climatology in weeks 1-2.
    [len(cases_for(split, data)[0]), 6, V, H, W]"""
    cases, _ = cases_for(split, data)
    abc, clim, inside = load_abc(cfg, data, cases), weekly(data.clim[cases]), (data.india > 0).astype(np.float32)
    anomaly = np.where(inside > 0, np.nan_to_num((abc - clim) / data.scale), 0)
    smoothed = clim + data.scale * smooth(anomaly, width) / np.maximum(smooth(inside, width), 1e-6)
    return rescale(np.where(np.isfinite(abc), smoothed, np.nan).astype(np.float32), split, data, cfg["calibration"])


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
        self.strong = {}                             # split -> mean and CRPS field of ABC_strong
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
        ABC_strong is smoothed, rescaled and has its own past errors as members, as our calibrated runs."""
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
            mean, crps_field = self.strong_reference(split)
            tables.append(self.table(mean, index, crps_field).assign(method="ABC_strong"))
            self.references[split] = pd.concat(tables)
        return self.references[split]

    def strong_reference(self, split):
        """Mean and CRPS field of ABC_strong, the reference to beat. Both [n, 6, V, H, W]"""
        if split not in self.strong:
            mean, rows = strong_abc(self.cfg, self.data, split), cases_for(split, self.data)[1]
            options = {**self.calibration, "source": "errors"}
            self.strong[split] = mean[rows], calibrated_crps(mean, split, self.data, options, self.cfg["train"]["device"])
        return self.strong[split]

    def intervals(self, run, split, draws=2000, block=13):
        """Gain of a run over ABC_strong with 95% intervals: circular block
        bootstrap over start dates (13 dates, about six weeks, per block), paired between the two.
        `years` counts the calendar years in which the run is better."""
        stored, d, index = np.load(run / "prediction.npz"), self.data, self.data.split[split]
        rows = np.searchsorted(stored["index"], index)
        weights, cells = d.india[self.cells], self.cells
        truth, clim = (weekly(a[index])[..., cells] for a in (d.truth, d.clim))
        by_date = {}                                 # metric -> (run, ABC), each [N, 6, V]
        for field in (stored["mean"][rows], self.strong_reference(split)[0]):
            f = field[..., cells]
            fa, ta = f - clim, truth - clim
            by_date.setdefault("rmse", []).append(np.sqrt((f - truth) ** 2 @ weights))
            by_date.setdefault("acc", []).append((fa * ta) @ weights / np.sqrt((fa**2 @ weights) * (ta**2 @ weights)))
        if "crps" in stored:
            by_date["crps"] = [field[..., cells] @ weights for field in (stored["crps"][rows], self.strong_reference(split)[1])]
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


class Events:
    """Extreme weeks: outside percentile 10 or 90 of the observed weeks of splits.train at the same
    cell and time of the year. All arrays are [case, week, cell]; members [case, member, week, V, cell]."""

    def __init__(self, cfg, data, cases):
        self.data, self.cells, self.year = data, data.india > 0, data.init[cases].astype("datetime64[Y]")
        self.truth = torch.from_numpy(weekly(data.truth[cases])[..., self.cells])
        self.limits = self.find_limits(cfg, data, cases)                        # [case, week, 3, V, cell]
        self.happened, self.weights = {}, {}
        for name, (variable, which, sign) in EVENTS.items():
            v = data.targets.index(variable)
            self.happened[name] = (sign * (self.truth[:, :, v] - self.limits[:, :, which, v]) > 0).float()
            weight = torch.isfinite(self.truth[:, :, v]) * torch.from_numpy(data.india[self.cells])
            if variable == "tp":                    # no heavy rain in the dry season, no dry week in a desert
                weight = weight * (self.limits[:, :, 2 if sign > 0 else 1, v] > cfg["extremes"]["min_rain"])
            self.weights[name] = weight

    def find_limits(self, cfg, data, cases):
        first, last = cfg["splits"]["train"]
        era5 = xr.open_zarr(Path(cfg["paths"]["cache"]) / "era5.zarr").sel(time=slice(str(first), str(last)))
        daily = np.stack([era5[v].values for v in data.targets], axis=1)[..., self.cells]
        total = np.cumsum(np.concatenate([np.zeros_like(daily[:1]), daily]), axis=0, dtype="f8")
        week = torch.from_numpy((total[7:] - total[:-7]) / 7).float()           # every 7-day mean, by its last day
        day_of_year = lambda t: ((t.astype("datetime64[D]") - t.astype("datetime64[Y]").astype("datetime64[D]")) / DAY).astype(int)
        last_day = day_of_year(data.init[cases][:, None] + 7 * np.arange(1, 7) * DAY)
        limits = torch.empty(366, 3, *week.shape[1:])
        for day in np.unique(last_day):
            gap = np.abs(day_of_year(era5.time.values[6:]) - day)
            near = np.minimum(gap, 365 - gap) <= cfg["extremes"]["window"]
            limits[day] = torch.quantile(week[torch.from_numpy(near)], torch.tensor([0.1, 0.5, 0.9]), dim=0)
        return limits[torch.from_numpy(last_day)]

    def probability(self, members, rows=slice(None)):
        """Share of the members beyond the limit."""
        limits, result = self.limits[rows].to(members.device), {}
        for name, (variable, which, sign) in EVENTS.items():
            v = self.data.targets.index(variable)
            result[name] = (sign * (members[:, :, :, v] - limits[:, None, :, which, v]) > 0).float().mean(dim=1).cpu()
        return result

    def tail_crps(self, members, rows=slice(None)):
        """CRPS that only counts what happens beyond the limit (threshold-weighted CRPS)."""
        result = {}
        for name, (variable, which, sign) in EVENTS.items():
            v = self.data.targets.index(variable)
            limit = self.limits[rows][:, :, which, v].to(members.device)
            beyond = lambda x, t: sign * torch.maximum(sign * x, sign * t)
            result[name] = torch.cat([ensemble_crps(beyond(m, t[:, None]), beyond(y, t)).cpu() for m, t, y in zip(
                members[:, :, :, v].split(64), limit.split(64), self.truth[rows][:, :, v].to(members.device).split(64))])
        return result

    def table(self, probability, reference, rows, tails=None, draws=2000, block=13):
        """Brier score gain over `reference` with a paired block bootstrap (as Scorer.intervals), and over
        always saying 10%. auc: chance to rank an event above a non-event, 0.5 = none.
        forecast, observed: mean probability and frequency. calibration_error: mean gap between the two
        in ten probability bins. tail_crps: gain in the threshold-weighted CRPS, tails = (ours, reference)."""
        count, result = len(rows), []
        rng = np.random.default_rng(0)
        sample = ((rng.integers(0, count, size=(draws, -(-count // block)))[..., None] + np.arange(block)) % count).reshape(draws, -1)[:, :count]
        years = [np.flatnonzero(self.year[rows] == y) for y in np.unique(self.year[rows])]
        for name in EVENTS:
            for label, weeks in (("W1-2", slice(0, 2)), ("W3-6", slice(2, 6))):
                y, w = self.happened[name][rows][:, weeks], self.weights[name][rows][:, weeks]
                p, q = probability[name][:, weeks], reference[name][:, weeks]
                by_date = lambda field: (field.nan_to_num() * w).sum(dim=(1, 2)).numpy()
                mine, other, constant = (by_date((x - y) ** 2) for x in (p, q, torch.full_like(p, 0.1)))
                gain = lambda a, b, s=np.arange(count): 100 * (1 - a[s].sum(axis=-1) / b[s].sum(axis=-1))
                low, high = np.percentile(gain(mine, other, sample), [2.5, 97.5])
                bins = (p * 1000).round().long().flatten()
                hit, miss = (torch.zeros(1001).index_add(0, bins, (w * x).flatten()) for x in (y, 1 - y))
                hit_share, miss_share = hit / hit.sum(), miss / miss.sum()
                tenth = torch.arange(1001).div(100, rounding_mode="floor").clamp(max=9)
                share = lambda field: torch.zeros(10).index_add(0, tenth, field)
                gap = share((hit + miss) * torch.arange(1001) / 1000) - share(hit)
                row = {"event": name, "weeks": label, "gain": gain(mine, other), "low": low, "high": high,
                       "years": f"{sum(gain(mine, other, s) > 0 for s in years)}/{len(years)}",
                       "over_climatology": gain(mine, constant), "reference_over_climatology": gain(other, constant),
                       "auc": ((hit_share.flip(0).cumsum(0).flip(0) - hit_share / 2) * miss_share).sum().item(),
                       "forecast": ((p * w).sum() / w.sum()).item(), "observed": ((y * w).sum() / w.sum()).item(),
                       "calibration_error": (gap.abs().sum() / w.sum()).item()}
                if tails:
                    row["tail_crps"] = gain(*(by_date(t[name][:, weeks]) for t in tails))
                result.append(row)
        return pd.DataFrame(result)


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
        print(f"{run.name}: gain over ABC_strong (rmse and crps in %, acc absolute), 95% interval\n{table.round(3).to_string(index=False)}\n")
    text = summary(args.split)
    Path(f"results_{args.split}.md").write_text(text)
    print(text)
