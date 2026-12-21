"""Turn a forecast mean into a calibrated ensemble. Works for any model, and for ABC.

    python calibrate.py runs/updated_x5                  -> runs/updated_x5_errors/prediction.npz
    python calibrate.py runs/updated_x5 calibration.source=fuxi --split dev
    python calibrate.py runs/final_unet+runs/final_fno --name final      the average of two runs

First the anomalies of the mean are rescaled: one factor per week and variable, the one that
gave the lowest squared error in the past (`rescale`). Then the spread. Two sources:

    errors   mean + the forecast's own past errors in the same season (no fitted number)
    fuxi     mean + FuXi's members, widened by one factor per week and variable: the
             factor with the lowest CRPS over the finished past forecasts

Both are causal: a start date only uses forecasts whose target week has already ended.
They learn from the years since `unseen_since`, because FuXi's errors are too small in the
years it was trained on. Older years are only used while there are too few unseen cases.
Rain is handled as its cube root, because its errors are strongly skewed.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml

from data import load_config, load_data, weekly
from experts import DAY

FACTORS = (0.75, 1, 1.25, 1.5, 1.75, 2, 2.5, 3, 3.5, 4, 5, 6, 8, 10, 12)


def ensemble_crps(members, target):
    """Fair CRPS over axis 1."""
    count = members.shape[1]
    ordered = members.sort(dim=1).values
    rank = torch.arange(count, device=members.device) * 2 - count + 1
    spread = (rank.view(1, -1, *[1] * (target.ndim - 1)) * ordered).sum(dim=1) / (count * (count - 1))
    return (ordered - target[:, None]).abs().mean(dim=1) - spread


def finished(init, rows, years, margin, unseen_since, enough=40):
    """[6, len(rows), N] True where start date j may be used for start date rows[i]: its target
    week is over, it is at most `years` old and within `margin` days of the same time of year.
    With `enough` such cases since the year `unseen_since`, only those are used."""
    age = (init[rows][:, None] - init[None]) / DAY
    season = np.abs((age + 182.625) % 365.25 - 182.625)
    near = (season <= margin) & (age <= years * 365.25)
    past = np.stack([near & (age >= 7 * (week + 1)) for week in range(6)])
    unseen = past & (init >= np.datetime64(f"{unseen_since}-01-01"))
    return torch.from_numpy(np.where(unseen.sum(axis=2, keepdims=True) >= enough, unseen, past))


def root(field, rain):
    """Cube root of the rain. The last two axes are variable and cell."""
    field = field.clone()
    if rain is not None:
        field[..., rain, :] = field[..., rain, :].clamp(min=0) ** (1 / 3)
    return field


def add_spread(mean, shape, rain, steps=25):
    """Members [N, M, 6, V, C] = mean + shape, where `shape` is in cube-root units for rain.

    Cubing and clipping at zero would raise the average rain. So the centre of the rain
    members is first moved down, by bisection, until their average is `mean` again."""
    centre = root(mean, rain)[:, None]
    if rain is None:
        return centre + shape
    target, own = mean[:, None, :, rain].clamp(min=0), shape[..., rain, :]
    low, high = -own.abs().amax(dim=1, keepdim=True), centre[..., rain, :]      # too dry, too wet
    for _ in range(steps):
        middle = (low + high) / 2
        wet = ((middle + own).clamp(min=0) ** 3).mean(dim=1, keepdim=True) > target
        low, high = torch.where(wet, low, middle), torch.where(wet, middle, high)
    members = centre + shape
    members[..., rain, :] = (high + own).clamp(min=0) ** 3
    return members


def past_errors(mean, truth, usable, count, rain):
    """`count` past errors for each row of `usable`, spread evenly over its cases, minus their
    mean. Whole maps are taken, so the members keep realistic spatial patterns."""
    error = root(truth, rain) - root(mean, rain)
    seen = torch.isfinite(error).all(dim=-1).all(dim=-1)                        # [N, 6]
    shape = torch.zeros(usable.shape[1], count, *mean.shape[1:], device=mean.device)
    for week in range(6):
        allowed = usable[week].to(mean.device) & seen[:, week]
        for i in range(len(allowed)):
            cases = allowed[i].nonzero().flatten()
            if len(cases) > 1:
                chosen = cases[torch.linspace(0, len(cases) - 1, count, device=mean.device).round().long()]
                shape[i, :, week] = error[chosen, week] - error[chosen, week].mean(dim=0)
    return shape


def widened(mean, members, truth, usable, weights, rain, rows):
    """Members moved to `mean`, times the factor that was best in the past."""
    def shape(i):
        own = root(members[i].to(mean.device), rain)
        return own - own.mean(dim=1, keepdim=True)

    past = torch.zeros(len(FACTORS), len(rows), 6, mean.shape[2], device=mean.device)
    for i in torch.arange(len(mean)).split(64):
        own, allowed = shape(i), usable[:, :, i].to(mean)
        for f, factor in enumerate(FACTORS):
            crps = ensemble_crps(add_spread(mean[i], factor * own, rain), truth[i]) @ weights   # [n, 6, V]
            past[f] += torch.einsum("sij,jsv->isv", allowed, crps.nan_to_num())
    best = torch.tensor(FACTORS, device=mean.device)[past.argmin(dim=0)]
    best = torch.where(past.amax(dim=0) > 0, best, 1.0)                         # no past: as FuXi
    return best[:, None, ..., None] * shape(torch.from_numpy(rows))


def calibrate(mean, members, truth, init, rows, weights, rain, options, device="cpu"):
    """
    mean     [N, 6, V, C]      weekly forecast mean at C cells, physical units
    members  [N, M, 6, V, C]   weekly FuXi members, physical units (only used by source: fuxi)
    truth    [N, 6, V, C]      observations, NaN if the week is not over
    init     [N]               start dates. Nothing outside these N cases is ever used
    rows     [n]               the cases to return
    weights  [C]               area weights
    rain     position of tp in V, or None
    returns  [n, M, 6, V, C]
    """
    mean, truth, weights = (torch.as_tensor(a).float().to(device) for a in (mean, truth, weights))
    if options["source"] == "errors":
        usable = finished(init, rows, options["years"], options["margin"], options["unseen_since"])
        shape = past_errors(mean, truth, usable, options["members"], rain)
    elif options["source"] == "fuxi":
        usable = finished(init, rows, options["years"], 183, options["unseen_since"])                    # all seasons
        shape = widened(mean, torch.as_tensor(members), truth, usable, weights, rain, rows)
    else:
        raise ValueError(f"unknown calibration.source: {options['source']}")
    return add_spread(mean[rows], shape, rain)


def rescale(mean, split, data, options):
    """Multiply the anomalies of `mean` [N, 6, V, H, W], the cases of `cases_for(split, data)`,
    by the best factor of the finished forecasts since `unseen_since`. `options["rescale"]`
    pseudo-cases pull the factor to 1; 0 switches this off."""
    prior = options["rescale"]
    if not prior:
        return mean
    cases, _ = cases_for(split, data)
    init, cells = data.init[cases], data.india > 0
    clim, truth = weekly(data.clim[cases]), weekly(data.truth[cases])
    forecast, observed = (mean - clim)[..., cells], (truth - clim)[..., cells]
    known = np.isfinite(forecast * observed).all(axis=-1)                       # [N, 6, V]
    product = np.where(known, np.nan_to_num(forecast * observed) @ data.india[cells], 0)
    square = np.where(known, np.nan_to_num(forecast**2) @ data.india[cells], 0)
    unseen = init >= np.datetime64(f"{options['unseen_since']}-01-01")
    factor = np.ones((len(cases), 6, mean.shape[2]), np.float32)
    for week in range(6):
        over = (init[None] + 7 * (week + 1) * DAY <= init[:, None]) & unseen    # [now, past]
        count = over @ known[:, week].astype(float)
        typical = over @ square[:, week] / np.maximum(count, 1)
        fitted = (over @ product[:, week] + prior * typical) / np.maximum(over @ square[:, week] + prior * typical, 1e-9)
        factor[:, week] = np.where(count > 0, fitted, 1)
    result = clim + factor[..., None, None] * (mean - clim)
    if "tp" in data.targets:
        rain = data.targets.index("tp")
        result[:, :, rain] = np.maximum(result[:, :, rain], 0)
    return result.astype(np.float32)


def cases_for(split, data):
    """Start dates that may be used to calibrate a split, and the rows of the split in them.
    The test and final years are left out as long as only development years are scored."""
    index = data.split[split]
    if split in ("dev", "val", "recent"):
        cases = np.concatenate([data.split[name] for name in ("train", "val", "recent")])
    else:
        cases = np.arange(index.max() + 1)
    return cases, np.searchsorted(cases, index)


def calibrated_crps(mean, split, data, options, device):
    """CRPS [n, 6, V, H, W] over India of the calibrated ensemble around `mean`, which holds
    the cases of `cases_for(split, data)`."""
    cases, rows = cases_for(split, data)
    cells = data.india > 0
    rain = data.targets.index("tp") if "tp" in data.targets else None
    raw, truth = (weekly(a[cases])[..., cells] for a in (data.forecasts["raw"], data.truth))
    members = None
    if options["source"] == "fuxi":
        members = raw[:, None] + data.deviation[cases].cpu().numpy()[..., cells] * data.scale[..., cells]
    ensemble = calibrate(mean[..., cells], members, truth, data.init[cases], rows, data.india[cells], rain, options, device)
    observed = torch.as_tensor(truth[rows]).float().to(device)
    field = np.full((len(rows), *mean.shape[1:]), np.nan, np.float32)
    field[..., cells] = torch.cat([ensemble_crps(m, t) for m, t in zip(ensemble.split(64), observed.split(64))]).cpu().numpy()
    return field


def predict_mean(run, cfg, data, cases):
    """Ensemble mean of a trained run for any start dates. [len(cases), 6, V, H, W]

    Every year is forecast by the weights that were in use then; the years up to 2017 share
    the first ones, so for the training years this is not an honest forecast."""
    from train import Trainer
    states = torch.load(run / "model.pt", weights_only=False)
    states = {year: s if isinstance(s, list) else [s] for year, s in states.items()}     # early runs: one network, no list
    trainers = [Trainer(cfg, data, 0) for _ in states[2017]]
    years = data.init[cases].astype("datetime64[Y]").astype(int) + 1970
    result = np.empty((len(cases), 6, *data.scale.shape), np.float32)
    for first in sorted(states):
        last = min([y for y in states if y > first], default=9999)
        rows = np.flatnonzero((years < last) & ((years >= first) | (first == 2017)))
        if len(rows) == 0:
            continue
        for trainer, state in zip(trainers, states[first]):
            trainer.model.load_state_dict(state)
        for part in np.array_split(rows, -(-len(rows) // 256)):
            mean = sum(t.predict(cases[part]).mean(dim=1) for t in trainers) / len(trainers)
            result[part] = mean.numpy() * data.scale + weekly(data.clim[cases[part]])
    return result


def forecast_mean(names, split, options):
    """Rescaled mean forecast of a run, or of the average of several runs joined by +.
    Returns the settings and data of the last run, its cases, the rows of the split and the mean."""
    from evaluate import run_config
    means = []
    for run in names.split("+"):
        cfg = {**run_config(Path(run)), "calibration": options}
        data = load_data(cfg)
        cases, rows = cases_for(split, data)
        means.append(predict_mean(Path(run), cfg, data, cases))
    return cfg, data, cases, rows, rescale(np.mean(means, axis=0), split, data, options)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", help="a run, or several joined by + to be averaged")
    parser.add_argument("--name", help="default: <run>_<source>")
    parser.add_argument("settings", nargs="*", help="such as calibration.source=fuxi")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "final"])
    args = parser.parse_args()
    options, runs = load_config(args.settings)["calibration"], [Path(run).name for run in args.runs.split("+")]
    cfg, data, cases, rows, mean = forecast_mean(args.runs, args.split, options)
    crps = calibrated_crps(mean, args.split, data, options, cfg["train"]["device"])
    cfg.update(name=args.name or f"{runs[0]}_{options['source']}", average_of=runs)
    out = Path("runs") / cfg["name"]
    out.mkdir(exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    np.savez(out / "prediction.npz", index=cases[rows], mean=mean[rows], crps=crps)
    print(f"wrote {out}/prediction.npz with the {args.split} dates. Next: python evaluate.py {out} --split {args.split}")


if __name__ == "__main__":
    main()
