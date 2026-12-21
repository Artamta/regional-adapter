"""Data: build the cache once with `python data.py`, then `load_data(cfg)` everywhere."""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import yaml

from experts import DAY, compute_experts, match_skill, observations, smooth

VARIABLES = ["tp", "t2m", "msl", "u850", "v850", "u500", "v500", "u250", "v250"]
ERA5_FILES = {"tp": "pr", "t2m": "tas"}
LEAD_DAYS = 42
TARGETS = ["tp", "t2m"]


# ---------------------------------------------------------------- config
def load_config(overrides=(), path=Path(__file__).with_name("config.yaml")):
    """Read a config file and apply `section.key=value` overrides."""
    cfg = yaml.safe_load(Path(path).read_text())
    for item in overrides:
        key, value = item.split("=", 1)
        *sections, last = key.split(".")
        node = cfg
        for section in sections:
            node = node[section]
        if last not in node:
            raise KeyError(f"unknown setting: {key}")
        old, new = node[last], yaml.safe_load(value)
        node[last] = float(new) if isinstance(old, float) else new
    return cfg


# ---------------------------------------------------------------- cache
def read_forecast(path):
    """One start date: daily ensemble mean and spread [42, variable, lat, lon],
    and weekly means of every member [51, 6, target, lat, lon]"""
    with xr.open_dataset(path) as ds:
        members = np.stack([ds[v].values for v in VARIABLES], axis=2)
    if not np.isfinite(members).all():
        raise ValueError(f"missing values in {path}")
    members[:, :, 0] = members[:, :, 0].clip(min=0) * 24        # rain: mm/h -> mm/day
    targets = members[:, :, [VARIABLES.index(v) for v in TARGETS]]
    weekly = targets.reshape(len(members), 6, 7, *targets.shape[2:]).mean(axis=2)
    return members.mean(axis=0), members.std(axis=0, ddof=1), weekly


def build_cache(cfg, workers=24):
    """Reduce the raw files to data/forecast.zarr, data/members.zarr and data/era5.zarr."""
    cache = Path(cfg["paths"]["cache"])
    cache.mkdir(parents=True, exist_ok=True)
    files = sorted((f for d in cfg["paths"]["forecasts"] for f in Path(d).glob("*.nc")), key=lambda f: f.stem)
    init = np.array([f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:]}" for f in files], "datetime64[ns]")
    with xr.open_dataset(files[0]) as ds:
        lat, lon = ds.latitude.values, ds.longitude.values

    shape = (len(files), LEAD_DAYS, len(VARIABLES), len(lat), len(lon))
    mean, std = np.empty(shape, np.float32), np.empty(shape, np.float32)
    members = np.empty((len(files), 51, 6, len(TARGETS), len(lat), len(lon)), np.float32)
    with Pool(workers) as pool:
        for i, (m, s, e) in enumerate(pool.imap(read_forecast, files, chunksize=4)):
            mean[i], std[i], members[i] = m, s, e
            if (i + 1) % 250 == 0:
                print(f"read {i + 1}/{len(files)} forecasts", flush=True)
    dims = ("init", "lead_day", "variable", "lat", "lon")
    coords = {"init": init, "lead_day": np.arange(1, LEAD_DAYS + 1), "variable": VARIABLES, "lat": lat, "lon": lon}
    xr.Dataset({"mean": (dims, mean), "std": (dims, std)}, coords).chunk(init=64).to_zarr(cache / "forecast.zarr", mode="w")

    dims = ("init", "member", "week", "variable", "lat", "lon")
    coords = {"init": init, "variable": TARGETS, "lat": lat, "lon": lon}
    xr.Dataset({"members": (dims, members)}, coords).chunk(init=64).to_zarr(cache / "members.zarr", mode="w")

    era5 = []
    for name, stem in ERA5_FILES.items():
        years = []
        for year in range(1979, 2027):
            options = [Path(cfg["paths"]["era5"]) / f"{stem}_{year}{end}" for end in (".wb2.nc", ".nc")]
            with xr.open_dataset(next(p for p in options if p.exists())) as ds:
                years.append(ds["box"].sel(latitude=lat, longitude=lon).load())
        era5.append(xr.concat(years, "time").drop_attrs().rename(name))
    era5 = xr.merge(era5, join="inner").rename(latitude="lat", longitude="lon")
    if not (np.diff(era5.time) == DAY).all():
        raise ValueError("the ERA5 record has gaps")
    era5["tp"] = era5.tp.clip(min=0)
    era5.chunk(time=366).to_zarr(cache / "era5.zarr", mode="w")
    print(f"wrote {cache}/forecast.zarr {shape} and {cache}/era5.zarr ({era5.sizes['time']} days)")


# ---------------------------------------------------------------- model-ready arrays
@dataclass
class Data:
    """N start dates, S lead steps, C input channels, E experts, V targets, H x W grid."""

    init: np.ndarray         # [N] start dates
    x: torch.Tensor          # [N, S, C, H, W] standardised inputs
    experts: torch.Tensor    # [N, S, E, V, H, W] anomalies / scale
    y: torch.Tensor          # [N, 6, V, H, W] observed weekly anomaly / scale, NaN if not observed yet
    deviation: torch.Tensor  # [N, 51, 6, V, H, W] weekly FuXi member minus ensemble mean, / scale
    floor: torch.Tensor      # [N, 6, V, H, W] value of zero rain in the units of y
    clim: np.ndarray         # [N, S, V, H, W] physical units
    truth: np.ndarray        # [N, S, V, H, W] physical units
    forecasts: dict          # every expert in physical units, for scoring
    scale: np.ndarray        # [V, H, W] standard deviation of the observed anomaly, per cell
    india: np.ndarray        # [H, W] India area weights, sum to 1
    box: np.ndarray          # [H, W] area weights of the whole box, sum to 1
    channels: list           # names of the C channels
    split: dict              # name -> indices into N
    targets: list            # names of the V variables


def weekly(field):
    """[N, S, ...] -> [N, 6, ...]"""
    return field.reshape(len(field), 6, -1, *field.shape[2:]).mean(axis=2)


def split_indices(init, splits):
    """Start dates of each split. The last 42 days of train and val are dropped so
    that their target weeks do not run into the next split."""
    year = init.astype("datetime64[Y]").astype(int) + 1970
    result = {}
    for name, (first, last) in splits.items():
        keep = (year >= first) & (year <= last)
        if name in ("train", "val", "match"):
            keep &= init + LEAD_DAYS * DAY < np.datetime64(f"{last + 1}-01-01")
        result[name] = np.flatnonzero(keep)
    dev = np.concatenate([result["val"], result["recent"]])                # years for model choices
    result["dev"] = np.setdiff1d(dev, result.get("test", []))              # never a test year
    return result


def read_abc(cfg, targets, grid, index):
    """The full ABC baseline on our grid (NaN outside India). [len(index), 6, V, H, W]"""
    field = np.full((len(index), 6, len(targets), *grid), np.nan, np.float32)
    for v, name in enumerate(targets):
        for week in range(6):
            stored = np.load(Path(cfg["paths"]["abc_baseline"]) / f"india_era5_{name}_W{week + 1}.npz")
            values = stored["pred__abc"][index] / (7 if name == "tp" else 1)      # stored as mm/week
            field[:, week, v][:, stored["lat_index"], stored["lon_index"]] = values
    return field


def wind_features(field, inputs, lat, names):
    """Derived from the forecast winds [N, S, V, H, W]: vorticity850, divergence850,
    divergence250 (1/s x 1e5, without the small curvature term) and shear = u850 - u250 (m/s),
    a monsoon strength index."""
    wind = lambda name: field[:, :, inputs.index(name)]
    metres = 1.5 * 111195.0                                  # grid step; latitude falls with the row
    along = lambda a: np.gradient(a, metres, axis=-1) / np.cos(np.deg2rad(lat))[:, None]
    north = lambda a: -np.gradient(a, metres, axis=-2)
    formulas = {
        "vorticity850": lambda: 1e5 * (along(wind("v850")) - north(wind("u850"))),
        "divergence850": lambda: 1e5 * (along(wind("u850")) + north(wind("v850"))),
        "divergence250": lambda: 1e5 * (along(wind("u250")) + north(wind("v250"))),
        "shear": lambda: wind("u850") - wind("u250"),
    }
    return np.stack([formulas[name]() for name in names], axis=2).astype(np.float32)


def remove_season(field, init, train):
    """Subtract FuXi's own mean seasonal cycle, per lead step and cell, fitted on `train`."""
    angle = 2 * np.pi * ((init - np.datetime64("2000-01-01")) / DAY) / 365.25
    waves = np.stack([np.ones(len(init))] + [f(k * angle) for k in (1, 2, 3) for f in (np.sin, np.cos)], axis=1).astype(np.float32)
    flat = field.reshape(len(init), -1)
    return (flat - waves @ (np.linalg.pinv(waves[train]) @ flat[train])).reshape(field.shape)


def load_data(cfg):
    """Model-ready arrays. The result is saved in the cache, so a second call with the
    same settings and the same code is fast."""
    code = "".join(Path(__file__).with_name(f).read_text() for f in ("data.py", "experts.py"))
    settings = json.dumps([cfg[k] for k in ("data", "experts", "splits", "paths")])
    key = hashlib.sha1((code + settings).encode()).hexdigest()[:10]
    path = Path(cfg["paths"]["cache"]) / f"prepared-{key}.pt"
    if not path.exists():
        temporary = path.with_suffix(f".{os.getpid()}")
        torch.save(vars(prepare_data(cfg)), temporary)
        temporary.rename(path)                       # so that a half-written file is never read
    return Data(**torch.load(path, weights_only=False))


def prepare_data(cfg):
    cache = Path(cfg["paths"]["cache"])
    inputs, targets, step_days = cfg["data"]["inputs"], cfg["data"]["targets"], cfg["data"]["step_days"]
    if LEAD_DAYS % step_days or 7 % step_days:
        raise ValueError("step_days must be 1 or 7")

    era5 = xr.open_zarr(cache / "era5.zarr")
    forecast = xr.open_zarr(cache / "forecast.zarr")
    init, lat, lon = forecast.init.values, forecast.lat.values, forecast.lon.values
    truth_daily = np.stack([era5[v].values for v in targets], axis=1)

    def lead_steps(name, variables):
        daily = forecast[name].sel(variable=variables).values
        n, days, *rest = daily.shape
        return daily.reshape(n, days // step_days, step_days, *rest).mean(axis=2)

    mean, spread = lead_steps("mean", inputs), lead_steps("std", inputs)
    raw = lead_steps("mean", targets)
    raw_daily = forecast["mean"].sel(variable=targets).values
    split = split_indices(init, {**cfg["splits"], "match": cfg["data"]["match_years"]})
    train = split["train"]
    india = np.load(cfg["paths"]["india_mask"])["india_weight"].astype(np.float32)
    india /= india.sum()

    truth, clim, recent, scale = observations(truth_daily, era5.time.values, init, raw.shape[1], step_days, cfg["experts"])
    if cfg["data"]["match_skill"]:
        mix, a = match_skill(raw, truth, clim, init, cfg["data"]["fuxi_trained_until"], split["match"], india,
                             cfg["data"]["match_noise"])
        own = np.stack([a[:, targets.index(v)] if v in targets else a.mean(axis=1) for v in inputs], axis=1)
        mean, raw_daily = mix(mean, own), mix(raw_daily, a.repeat(step_days, axis=0))
        print("skill matching, share of FuXi signal kept, weeks 1-6:", dict(zip(targets, weekly(a[None])[0].T.round(2).tolist())))
    forecasts = compute_experts(raw_daily, truth, clim, recent, scale, init, step_days, cfg["experts"])
    if "abc" in cfg["experts"]["use"]:                       # weekly and only over India
        abc = read_abc(cfg, targets, raw.shape[-2:], np.arange(len(init)))
        forecasts["abc"] = np.where(np.isfinite(abc), abc, forecasts["debias"])

    anomaly = truth - clim
    scale = anomaly[train].std(axis=(0, 1))
    scale = np.maximum(scale, 0.05 * scale.mean(axis=(1, 2), keepdims=True))   # deserts: avoid dividing by ~0

    def standardise(field):
        sample = field[train]
        return (field - sample.mean(axis=(0, 1))) / (sample.std(axis=(0, 1)) + 1e-6)

    # ---- input channels
    n, steps, _, height, width = raw.shape
    shape = (n, steps, 1, height, width)
    target_day = init[:, None] + (np.arange(steps) * step_days + (step_days + 1) // 2) * DAY
    angle = 2 * np.pi * ((target_day - np.datetime64("2000-01-01")) / DAY) / 365.25
    grid_lat, grid_lon = np.meshgrid(np.linspace(-1, 1, height), np.linspace(-1, 1, width), indexing="ij")

    seasonal = (lambda field: remove_season(field, init, train)) if cfg["data"]["anomalies"] else (lambda field: field)
    parts, channels = [], []

    def add(field, names):
        parts.append(np.broadcast_to(field, (n, steps, len(names), height, width)).astype(np.float32))
        channels.extend(names)

    add(standardise(seasonal(mean)), [f"{v} mean" for v in inputs])
    if cfg["data"]["wind_features"]:
        names = cfg["data"]["wind_features"]
        add(standardise(seasonal(wind_features(mean, inputs, lat, names))), names)
    add(standardise(spread), [f"{v} spread" for v in inputs])
    for name, field in forecasts.items():
        if name == "climatology":
            add(standardise(field), [f"climatology {v}" for v in targets])
        else:
            add((field - clim) / scale, [f"{name} {v}" for v in targets])
    for k, name in enumerate(("last week", "week before")):
        add((recent[:, k] / scale)[:, None], [f"{name} {v}" for v in targets])
    add(np.sin(angle).reshape(n, steps, 1, 1, 1) * np.ones(shape), ["sin day"])
    add(np.cos(angle).reshape(n, steps, 1, 1, 1) * np.ones(shape), ["cos day"])
    add(np.stack([grid_lat, grid_lon, india > 0]), ["lat", "lon", "india"])

    members = xr.open_zarr(cache / "members.zarr").members.sel(variable=targets).values
    members -= members.mean(axis=1, keepdims=True)
    members -= members.mean(axis=1, keepdims=True)           # again: float32 rounding near 300 K
    members /= scale.astype(np.float32)
    floor = np.full((n, 6, len(targets), height, width), -np.inf, np.float32)
    if "tp" in targets:
        rain = targets.index("tp")
        floor[:, :, rain] = weekly(-clim / scale)[:, :, rain]

    stacked = np.stack([smooth((forecasts[e] - clim) / scale, width)
                        for width in cfg["experts"]["smooth"] for e in cfg["experts"]["use"]], axis=2)
    area = np.cos(np.deg2rad(lat))[:, None] * np.ones(width)
    return Data(
        init=init,
        x=torch.from_numpy(np.concatenate(parts, axis=2)),
        experts=torch.from_numpy(stacked.astype(np.float32)),
        y=torch.from_numpy(weekly(anomaly / scale).astype(np.float32)),
        deviation=torch.from_numpy(members), floor=torch.from_numpy(floor),
        clim=clim, truth=truth, forecasts=forecasts, scale=scale,
        india=india, box=(area / area.sum()).astype(np.float32),
        channels=channels, split=split, targets=targets,
    )


if __name__ == "__main__":
    build_cache(load_config(sys.argv[1:]))
