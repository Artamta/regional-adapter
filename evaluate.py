"""Score runs against raw FuXi, the experts and ABC, on weekly means over India.

    python evaluate.py runs/default runs/no_transformer --split val
    python evaluate.py --summary            all runs in one table, results_val.md
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from data import load_data
from model import build_model

UNITS = {"tp": "mm/day", "t2m": "K"}


def weekly(field):
    """[N, S, ...] -> [N, 6, ...]"""
    return field.reshape(len(field), 6, -1, *field.shape[2:]).mean(axis=2)


@torch.no_grad()
def predict(model, data, index, device="cpu", batch_size=64):
    """Corrected forecast in physical units. [len(index), S, V, H, W]"""
    model.eval()
    output = [
        model(data.x[i].to(device), data.experts[i].to(device)).float().cpu()
        for i in torch.as_tensor(index).split(batch_size)
    ]
    return data.to_physical(torch.cat(output).numpy(), index)


def load_abc(cfg, data, index):
    """The full ABC baseline on our grid (NaN outside India). [len(index), 6, V, H, W]"""
    field = np.full((len(index), 6, *data.truth.shape[2:]), np.nan, np.float32)
    for v, name in enumerate(data.targets):
        for week in range(6):
            stored = np.load(Path(cfg["paths"]["abc_baseline"]) / f"india_era5_{name}_W{week + 1}.npz")
            values = stored["pred__abc"][index] / (7 if name == "tp" else 1)      # stored as mm/week
            field[:, week, v][:, stored["lat_index"], stored["lon_index"]] = values
    return field


def score(forecast, truth, clim, weights, targets):
    """One row per variable and week. All inputs [N, 6, V, H, W].

    rmse, mae, bias, acc   computed over India for each start date, then averaged
    cell_bias              size of the time-mean error of a cell, averaged over cells
    """
    cells = weights > 0
    w = weights[cells]
    forecast, truth, clim = (a[..., cells] for a in (forecast, truth, clim))
    rows = []
    for v, name in enumerate(targets):
        for week in range(6):
            observed = np.isfinite(truth[:, week, v]).all(axis=1)
            f, t, c = (a[observed, week, v] for a in (forecast, truth, clim))
            error, fa, ta = f - t, f - c, t - c
            norm = np.sqrt((fa**2 @ w) * (ta**2 @ w))
            rows.append({
                "variable": name, "week": week + 1, "n": int(observed.sum()),
                "rmse": np.sqrt(error**2 @ w).mean(), "mae": (np.abs(error) @ w).mean(),
                "bias": (error @ w).mean(), "cell_bias": np.abs(error.mean(axis=0)) @ w,
                # climatology has no anomaly, so its acc is undefined
                "acc": np.mean((fa * ta) @ w / norm) if norm.min() > 1e-9 else np.nan,
            })
    return pd.DataFrame(rows)


def score_all(cfg, data, predictions, split):
    """Score {name: prediction} and every reference forecast on one split."""
    index = data.split[split]
    methods = {**{k: v[index] for k, v in data.forecasts.items()}, **predictions}
    methods = {name: weekly(field) for name, field in methods.items()}
    methods["ABC"] = load_abc(cfg, data, index)
    truth, clim = weekly(data.truth[index]), weekly(data.clim[index])
    tables = [score(f, truth, clim, data.india, data.targets).assign(method=m) for m, f in methods.items()]
    return pd.concat(tables).assign(split=split)


def load_run(run, device):
    cfg = yaml.safe_load((run / "config.yaml").read_text())
    data = load_data(cfg)
    model = build_model(cfg, data).to(device)
    model.load_state_dict(torch.load(run / "best.pt", map_location=device)["model"])
    return cfg, data, model


def show(table):
    order = list(dict.fromkeys(table.method))
    for metric in ("rmse", "bias", "cell_bias", "acc"):
        for name in table.variable.unique():
            part = table[table.variable == name].pivot(index="method", columns="week", values=metric).loc[order]
            unit = "" if metric == "acc" else f" [{UNITS[name]}]"
            print(f"\n{name} {metric}{unit}, weeks 1-6\n{part.round(3).to_string()}")


def summary(split):
    """Mean scores of all runs over weeks 1-2 and 3-6, one table per variable.

    The reference rows (raw FuXi, experts, ABC) come from the first run, `default`."""
    paths = sorted(Path("runs").glob(f"*/scores_{split}.csv"), key=lambda p: (p.parent.name != "default", p.parent.name))
    scores = [pd.read_csv(p) for p in paths]
    references = scores[0][scores[0].method != paths[0].parent.name]
    models = [table[table.method == path.parent.name] for path, table in zip(paths, scores)]
    table = pd.concat([references, *models])
    table["weeks"] = np.where(table.week <= 2, "W1-2", "W3-6")
    text = ""
    for v in table.variable.unique():
        mean = table[table.variable == v].pivot_table(
            index="method", columns="weeks", values=["rmse", "cell_bias", "acc"], sort=False, dropna=False
        )[["rmse", "cell_bias", "acc"]]
        gain = 100 * (1 - mean["rmse"] / mean["rmse"].loc["ABC"])
        header = ["method", "RMSE gain over ABC, W1-2", "W3-6", *(f"{m} {w}" for m, w in mean.columns)]
        text += f"\n## {v} [{UNITS[v]}]\n\n| " + " | ".join(header) + " |\n|" + "---|" * len(header) + "\n"
        for name in mean.index:
            row = [f"{g:+.1f}%" for g in gain.loc[name]] + [f"{x:.3f}" for x in mean.loc[name]]
            text += f"| {name} | " + " | ".join(row) + " |\n"
    return text


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="*", type=Path)
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--split", default="val", choices=["val", "test", "recent"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.summary:
        text = summary(args.split)
        Path(f"results_{args.split}.md").write_text(f"# All runs, {args.split} years, India\n{text}")
        raise SystemExit(print(text))

    tables = []
    for run in args.runs:
        cfg, data, model = load_run(run, args.device)
        prediction = predict(model, data, data.split[args.split], args.device)
        table = score_all(cfg, data, {run.name: prediction}, args.split)
        table.to_csv(run / f"scores_{args.split}.csv", index=False, float_format="%.5f")
        tables.append(table)
    show(pd.concat(tables).drop_duplicates(["method", "variable", "week"]))
