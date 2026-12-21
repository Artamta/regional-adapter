"""Climate modes as extra information for the adapter: ENSO, Indian Ocean Dipole, MJO and BSISO.

    python modes.py          download the public indices once and write data/modes.csv

Every value was known on the start date of the forecast (no filter that looks into the future):
    enso            weekly Nino3.4 sea surface temperature anomaly (NOAA CPC), last finished week
    iod             monthly Dipole Mode Index (HadISST, NOAA PSL), last finished month
    mjo1, mjo2      real-time OLR index ROMI (NOAA PSL), the day before
    bsiso1, bsiso2  our own, because the published BSISO index was not reachable: the two leading patterns of
                    tropical Asian rain (ERA5, last 5 days minus last 40 days, patterns from May-October 1979-2016)

`add_modes` gives them to the network as constant maps (cfg modes.inputs) and, with modes.expert, adds one more
expert: a regression of the observed anomaly on the modes at every cell, from all earlier years since 1991.
"""

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xarray as xr

from experts import DAY, observations

COLUMNS = {"enso": ["enso"], "iod": ["iod"], "mjo": ["mjo1", "mjo2"], "bsiso": ["bsiso1", "bsiso2"]}
SOURCES = {
    "nino_week": "https://www.cpc.ncep.noaa.gov/data/indices/wksst9120.for",
    "dmi_had": "https://psl.noaa.gov/gcos_wgsp/Timeseries/Data/dmi.had.long.data",
    "romi": "https://psl.noaa.gov/mjo/mjoindex/romi.cpcolr.1x.txt",
}
FIRST = np.datetime64("1991-02-15")         # ROMI starts in January 1991


# ---------------------------------------------------------------- the table
def bsiso(cache):
    rain = xr.open_zarr(cache / "global.zarr").tp.sortby("lat").sel(lat=slice(-12, 40), lon=slice(40, 160)).load()
    time = rain.time.values.astype("datetime64[D]")
    year, month = (time.astype(f"datetime64[{u}]").astype(int) for u in "YM")
    old = year + 1970 <= 2016
    angle = 2 * np.pi * (time - time.astype("datetime64[Y]")).astype(int) / 365.25
    waves = np.stack([np.ones(len(time))] + [f(k * angle) for k in (1, 2, 3) for f in (np.sin, np.cos)], axis=1)
    daily = rain.values.reshape(len(time), -1).astype("f8")
    daily -= waves @ (np.linalg.pinv(waves[old]) @ daily[old])
    total = np.cumsum(np.vstack([np.zeros(daily.shape[1]), daily]), axis=0)
    last = lambda n: np.vstack([np.full((n - 1, daily.shape[1]), np.nan), (total[n:] - total[:-n]) / n])
    field = (last(5) - last(40)) * np.sqrt(np.cos(np.deg2rad(np.repeat(rain.lat.values, rain.lon.size))))
    summer = old & np.isin(month % 12 + 1, range(5, 11)) & np.isfinite(field[:, 0])
    patterns = np.linalg.svd(field[summer] - field[summer].mean(axis=0), full_matrices=False)[2][:2]
    pair = field @ patterns.T
    return pd.DataFrame(pair / pair[summer].std(axis=0), index=time + np.timedelta64(1, "D"), columns=COLUMNS["bsiso"])   # known the next day


def build(cache, source):
    source.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if not (source / name).exists():
            urllib.request.urlretrieve(url, source / name)
    lines = [l for l in (source / "nino_week").read_text().splitlines() if l[1:3].isdigit()]
    middle = pd.to_datetime([l[1:10] for l in lines], format="%d%b%Y")
    enso = pd.Series([float(l[45:49]) for l in lines], index=middle + pd.Timedelta(days=4))
    rows = [l.split() for l in (source / "dmi_had").read_text().splitlines()[1:]]
    rows = [r for r in rows if len(r) == 13 and r[0].isdigit()]
    months = pd.date_range(f"{rows[0][0]}-02-01", periods=12 * len(rows), freq="MS")                    # known the next month
    iod = pd.Series(np.array([r[1:] for r in rows], float).ravel(), index=months)
    iod = iod[iod.abs() < 10]
    raw = np.loadtxt(source / "romi")
    days = pd.to_datetime(dict(year=raw[:, 0], month=raw[:, 1], day=raw[:, 2])) + pd.Timedelta(days=1)
    mjo = pd.DataFrame(raw[:, 4:6], index=days, columns=COLUMNS["mjo"])
    index = pd.date_range(FIRST, "2026-12-01")
    table = pd.DataFrame({"enso": enso.reindex(index, method="ffill"), "iod": iod.reindex(index, method="ffill")})
    table = table.join(mjo).join(bsiso(cache)).ffill()
    table.to_csv(cache / "modes.csv", index_label="date", float_format="%.4f")
    return table


def read(cache, init, use, shift_years=0):
    """Standardised modes known at each start date [N, columns]. shift_years: those of an earlier year (control)."""
    table = pd.read_csv(Path(cache) / "modes.csv", index_col="date", parse_dates=True)[[c for m in use for c in COLUMNS[m]]]
    old = table[: "2016-12-31"]
    table = (table - old.mean()) / old.std()
    return table.reindex(pd.DatetimeIndex(init) - pd.DateOffset(years=shift_years), method="ffill").values.astype(np.float32)


# ---------------------------------------------------------------- regression on the modes
def regression(cfg, init, targets, use, shift_years=0, ridge=100, window=6):
    """Observed weekly anomaly expected from the modes, physical units [N, 6, V, H, W].

    For every cell, week and time of the year (5-day bins, +-`window` bins) fitted on starts every 3 days since
    1991 whose six weeks ended before the year of the forecast. `ridge`: pseudo-cases pulling it to zero.
    """
    cache = Path(cfg["paths"]["cache"])
    era5 = xr.open_zarr(cache / "era5.zarr")
    daily, time = np.stack([era5[v].values for v in targets], axis=1), era5.time.values
    first = FIRST + np.timedelta64(365 * shift_years + 5, "D")
    starts = np.arange(first, time[-1].astype("datetime64[D]") - 45, 3).astype("datetime64[ns]")
    truth, clim, *_ = observations(daily, time, starts, 6, 7, cfg["experts"])
    y = (truth - clim).reshape(len(starts), -1)
    good = np.isfinite(y).all(axis=1)
    starts, y = starts[good], y[good]
    with_one = lambda t: np.column_stack([np.ones(len(t), np.float32), read(cache, t, use, shift_years)])
    x, season = with_one(starts), lambda t: (((t - t.astype("datetime64[Y]")) / DAY).astype(int) // 5).clip(max=72)
    year = lambda t: t.astype("datetime64[Y]").astype(int) + 1970
    usable, bins = year(starts + 42 * DAY) + 1, season(starts)              # first year that may learn from this case
    result, wanted = np.empty((len(init), y.shape[1]), np.float32), with_one(init)
    init_year, init_bin = year(init), season(init)
    for a in np.unique(init_year):
        xx, xy = np.zeros((73, x.shape[1], x.shape[1])), np.zeros((73, x.shape[1], y.shape[1]), np.float32)
        for b in range(73):
            i = (usable <= a) & (bins == b)
            xx[b], xy[b] = x[i].T @ x[i], x[i].T @ y[i]
        for b in np.unique(init_bin[init_year == a]):
            near = np.arange(b - window, b + window + 1) % 73
            slope = np.linalg.solve(xx[near].sum(axis=0) + ridge * np.eye(x.shape[1]), xy[near].sum(axis=0))
            i = (init_year == a) & (init_bin == b)
            result[i] = wanted[i] @ slope
    return result.reshape(len(init), *truth.shape[1:])


def add_modes(data, cfg):
    """Append the chosen modes to the inputs (and experts) of loaded data."""
    options = cfg.get("modes") or {}
    use = options.get("inputs") or []
    if not use:
        return data
    n, steps, _, height, width = data.x.shape
    values = torch.from_numpy(read(cfg["paths"]["cache"], data.init, use, options["shift_years"]))
    data.x = torch.cat([data.x, values[:, None, :, None, None].expand(n, steps, -1, height, width)], dim=2)
    data.channels = data.channels + [c for m in use for c in COLUMNS[m]]
    if options["expert"]:
        expected = regression(cfg, data.init, data.targets, use, options["shift_years"]) / data.scale
        data.experts = torch.cat([data.experts, torch.from_numpy(expected.astype(np.float32))[:, :, None]], dim=2)
    return data


if __name__ == "__main__":
    print(build(Path("data"), Path("data/source/modes")).describe().round(2))
