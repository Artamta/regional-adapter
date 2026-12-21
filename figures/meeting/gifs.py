"""Moving maps (GIF) for talks.

    python figures/meeting/gifs.py [folder]      under a minute, default folder figures/single/12_gifs/

bsiso_india_week1..4     one turn of the BSISO: observed rain anomaly, raw FuXi and our model
bsiso_asia               the same turn over tropical Asia, observed only (ERA5, 1991-2024)
monsoon_<year>_week1..3  rain of every forecast from May to October (test years 2019-2021)
temperature_<year>_week1..2  temperature anomaly of every forecast of the year

Needs data/climate_modes.npz (climate_modes.py), data/modes.csv (modes.py) and, for bsiso_asia, data/global.zarr and
data/source/coastline.geojson (Natural Earth, 1:110m).
"""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
from PIL import Image

import single
from draw import BLUE_RED, DRY_WET, draw_map, india_outline, plots, plt

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "figures/single/12_gifs")
DAY, WIDTH = np.timedelta64(1, "D"), 25                                 # smoothing over the cycle, degrees
TURN = np.arange(0, 360, 10)
RAIN_BINS, HEAT_BINS = [0, 1, 2, 4, 6, 8, 12, 16, 24, 32], [-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6]
ANOMALY_BINS = [-8, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 8]


def fields():
    with np.load("data/climate_modes.npz") as stored:
        return {k: stored[k] for k in ("init", "lat", "lon", "cells", "weights", "clim", "truth", "raw", "ours", "targets")}


def turn_weights(times):
    """How much each date counts at every step of one turn of an active BSISO, May to October. [step, date]"""
    table = pd.read_csv("data/modes.csv", index_col="date", parse_dates=True).reindex(pd.DatetimeIndex(times), method="ffill")
    use = table.index.month.isin(range(5, 11)) & (np.hypot(table.bsiso1, table.bsiso2) >= 1)
    angle = np.rad2deg(np.arctan2(-table.bsiso2, table.bsiso1)).values                    # grows with time
    distance = (angle - TURN[:, None] + 180) % 360 - 180
    weight = np.exp(-0.5 * (distance / WIDTH) ** 2) * use.values
    return weight / weight.sum(axis=1, keepdims=True)


def save(figure, name, frames, change, rate):
    """Draw every frame with change(frame) and write one looping GIF; rate in frames per second."""
    images = []
    for frame in frames:
        change(frame)
        figure.canvas.draw()
        images.append(Image.fromarray(np.asarray(figure.canvas.buffer_rgba())[..., :3].copy()))
    palette = images[len(images) // 2].quantize(128)
    images = [i.quantize(palette=palette, dither=Image.Dither.NONE) for i in images]
    OUT.mkdir(parents=True, exist_ok=True)
    images[0].save(OUT / f"{name}.gif", save_all=True, append_images=images[1:], duration=int(1000 / rate), loop=0, optimize=True)
    plt.close(figure)
    print(f"{name}.gif  {len(images)} frames  {(OUT / f'{name}.gif').stat().st_size / 1e6:.1f} MB", flush=True)


def three_maps(name, title, d, stacks, labels, cmap, bins, unit, rate, score):
    """Observed, raw FuXi and our model side by side; stacks: three arrays [frame, cell]."""
    figure, axes = plt.subplots(1, 3, figsize=(13, 5.6), dpi=80, layout="none")
    figure.subplots_adjust(left=0.01, right=0.9, top=0.78, bottom=0.02, wspace=0.02)
    figure.text(0.02, 0.93, title, fontsize=20, weight="bold")
    moving = figure.text(0.02, 0.865, "", fontsize=17, color="#46505c")
    outline, images, notes = india_outline(d), [], []
    for axis, stack, label in zip(axes, stacks, ("Observed (ERA5)", "Raw FuXi", "Our model")):
        images.append(draw_map(axis, stack[0], d, outline, "", cmap, np.array(bins), extend="max" if bins[0] == 0 else "both"))
        axis.set_title(label, loc="center", fontsize=17, pad=2)
        notes.append(axis.text(0.98, 0.06, "", transform=axis.transAxes, ha="right", fontsize=15))
    bar = figure.colorbar(images[0], cax=figure.add_axes([0.915, 0.1, 0.014, 0.6]), label=unit, ticks=bins)
    bar.outline.set_visible(False)
    bar.ax.tick_params(size=0, labelsize=13)

    def change(i):
        moving.set_text(labels[i])
        for k, (image, stack) in enumerate(zip(images, stacks)):
            field = np.full(d["cells"].shape, np.nan)
            field[d["cells"]] = stack[i]
            image.set_array(field)
            notes[k].set_text(score(stack[i], stacks[0][i]) if k else "")

    save(figure, name, range(len(stacks[0])), change, rate)


def bsiso_india(week):
    d, w = fields(), None
    w, v = d["weights"], list(d["targets"]).index("tp")
    turn = turn_weights(d["init"])
    match = lambda a, b: f"match {(a * b) @ w / np.sqrt((a**2 @ w) * (b**2 @ w)):.2f}"
    labels = [f"May-October 2017-2024, {single.ahead(week)}    " + "●" * (1 + i * 12 // len(TURN)) + "○" * (11 - i * 12 // len(TURN)) for i in range(len(TURN))]
    three_maps(f"bsiso_india_week{week + 1}", "Rainfall during one turn of the BSISO (about 40 days)", d,
               [turn @ d[k][:, week, v] for k in ("truth", "raw", "ours")], labels, DRY_WET, ANOMALY_BINS, "rain anomaly [mm/day]", 7, match)


def season(year, week, variable):
    d = fields()
    w, v, month = d["weights"], list(d["targets"]).index(variable), pd.DatetimeIndex(d["init"]).month
    rain = variable == "tp"
    chosen = (pd.DatetimeIndex(d["init"]).year == year) & (np.isin(month, range(5, 11)) if rain else True)
    base = d["clim"][chosen, week, v] if rain else 0
    stacks = [np.maximum(base + d[k][chosen, week, v], 0) if rain else d[k][chosen, week, v] for k in ("truth", "raw", "ours")]
    first = pd.DatetimeIndex(d["init"][chosen]) + pd.Timedelta(days=7 * week + 1)
    labels = [f"week of {a:%d %B %Y}, forecast {single.ahead(week)}" for a in first]
    unit = "mm/day" if rain else "°C from normal"
    error = lambda a, b: f"error {np.sqrt((a - b) ** 2 @ w):.1f}"
    three_maps(f"{'monsoon' if rain else 'temperature'}_{year}_week{week + 1}", f"Monsoon {year}: weekly rainfall" if rain else f"{year}: weekly temperature anomaly",
               d, stacks, labels, plt.get_cmap("YlGnBu") if rain else BLUE_RED, RAIN_BINS if rain else HEAT_BINS, unit, 4 if rain else 6, error)


def bsiso_asia():
    rain = xr.open_zarr("data/global.zarr").tp.sortby("lat").sel(lat=slice(-15, 42), lon=slice(38, 165), time=slice("1991-03-01", "2024-12-31")).load()
    daily = rain.values
    day = rain.time.dt.dayofyear.values
    angle = 2 * np.pi * day / 365.25
    waves = np.stack([np.ones(len(day))] + [f(k * angle) for k in (1, 2, 3) for f in (np.sin, np.cos)], axis=1)
    flat = daily.reshape(len(day), -1).astype("f8")
    flat -= waves @ (np.linalg.pinv(waves) @ flat)
    maps = xr.DataArray((turn_weights(rain.time.values) @ flat).reshape(len(TURN), *daily.shape[1:]), dims=("step", "lat", "lon"), coords={"lat": rain.lat, "lon": rain.lon})
    maps = maps.interp(lat=np.arange(-10.5, 39.1, 0.75), lon=np.arange(42, 160.1, 0.75), method="cubic").values
    lat, lon = np.arange(-10.5, 39.1, 0.75), np.arange(42, 160.1, 0.75)
    figure, axis = plt.subplots(figsize=(13, 6.6), dpi=80, layout="none")
    figure.subplots_adjust(left=0.06, right=0.89, top=0.83, bottom=0.07)
    figure.text(0.06, 0.93, "The BSISO: rain bands moving from the equator to India", fontsize=20, weight="bold")
    figure.text(0.06, 0.875, "Observed rain anomaly (ERA5), average of active periods, May-October 1991-2024", fontsize=15, color="#46505c")
    bins = np.array([-6, -4, -3, -2, -1, -0.5, 0.5, 1, 2, 3, 4, 6])
    norm = plt.matplotlib.colors.BoundaryNorm(bins, DRY_WET.N, extend="both")
    drawn = [None]
    bar = figure.colorbar(plt.cm.ScalarMappable(norm, DRY_WET), cax=figure.add_axes([0.905, 0.12, 0.014, 0.66]), label="rain anomaly [mm/day]", ticks=bins)
    bar.outline.set_visible(False)
    for feature in json.loads(Path("data/source/coastline.geojson").read_text())["features"]:
        lines = feature["geometry"]["coordinates"]
        for line in lines if feature["geometry"]["type"] == "MultiLineString" else [lines]:
            axis.plot(*np.array(line)[:, :2].T, color="#333333", lw=1.1, zorder=3)
    axis.set(xlim=(42, 160), ylim=(-10.5, 39), aspect=1.05, xticks=range(60, 161, 20), yticks=range(0, 31, 10))
    axis.set_xticklabels([f"{x}°E" for x in range(60, 161, 20)], fontsize=13)
    axis.set_yticklabels(["0°", "10°N", "20°N", "30°N"], fontsize=13)

    def change(i):
        if drawn[0]:
            drawn[0].remove()
        drawn[0] = axis.contourf(lon, lat, maps[i], levels=bins, cmap=DRY_WET, norm=norm, extend="both", zorder=1)

    save(figure, "bsiso_asia", range(len(TURN)), change, 7)


def run(job):
    globals()[job[0]](*job[1:])


if __name__ == "__main__":
    jobs = [("bsiso_asia",)] + [("bsiso_india", w) for w in range(4)] + [("season", y, w, "tp") for y in (2019, 2020, 2021) for w in (0, 1, 2)]
    jobs += [("season", 2020, w, "t2m") for w in (0, 1)]
    with Pool(len(jobs)) as pool:
        pool.map(run, jobs, chunksize=1)
