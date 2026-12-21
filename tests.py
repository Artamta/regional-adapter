"""Run with `python tests.py`. Checks on the real cache."""

import copy
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import xarray as xr

import experts
import modes
from calibrate import calibrate, cases_for, ensemble_crps, finished, rescale
from data import load_config, load_data, weekly
from evaluate import Events, crps, run_config
from extremes import network_probability
from model import build_model
from train import Trainer


def load_raw(cfg):
    era5 = xr.open_zarr("data/era5.zarr")
    forecast = xr.open_zarr("data/forecast.zarr")
    truth = np.stack([era5.tp.values, era5.t2m.values], axis=1)
    daily = forecast["mean"].sel(variable=["tp", "t2m"]).values
    return daily, truth, era5.time.values, forecast.init.values


def test_no_future_leak(cfg, raw, truth, time, init):
    """Changing every observation after a start date must not change its experts."""
    cut = np.datetime64("2015-07-01", "ns")
    changed = truth.copy()
    changed[time > cut] += 50

    def run(record):
        observed = experts.observations(record, time, init, 6, 7, cfg["experts"])
        return experts.compute_experts(raw, *observed, init, 7, cfg["experts"]), observed[2]

    with ThreadPoolExecutor(2) as pool:
        (before, seen), (after, seen_changed) = pool.map(run, (truth, changed))
    past = init <= cut
    for name in ("debias", "lagged", "persistence", "climatology"):
        assert np.array_equal(before[name][past], after[name][past]), f"{name} sees the future"
        assert not np.array_equal(before[name][~past], after[name][~past]), f"{name} ignores the past"
    assert np.array_equal(seen[past], seen_changed[past])


def test_lead_alignment(raw, truth, time, init):
    """Forecast day k must verify on start date + k: week 1 fits best without a shift."""
    start = experts.day_index(init, time)[:2000]
    error = {}
    for shift in (-1, 0, 1):
        observed = experts.step_means(truth, start + shift, 1, 7)
        error[shift] = np.sqrt(((observed - raw[:2000, :7].mean(axis=1, keepdims=True)) ** 2).mean(axis=(0, 1, 3, 4)))
    assert (error[0] < error[-1]).all() and (error[0] < error[1]).all(), error


def test_matches_abc_truth(cfg, data):
    """Our truth and raw forecast equal those of the stored ABC baseline.

    Raw forecasts are compared after 2016 only: skill matching changes the earlier ones."""
    unseen = data.init >= np.datetime64("2017-01-01")
    for v, (name, factor) in enumerate((("tp", 7), ("t2m", 1))):
        for s in (0, 5):
            abc = np.load(f"{cfg['paths']['abc_baseline']}/india_era5_{name}_W{s + 1}.npz")
            assert np.array_equal(abc["init_dates"], data.init.astype("datetime64[D]"))
            for key, ours in (("obs", data.truth), ("pred__raw_fuxi", data.forecasts["raw"])):
                cells = ours[:, s, v][:, abc["lat_index"], abc["lon_index"]] * factor
                rows = slice(None) if key == "obs" else unseen
                np.testing.assert_allclose(cells[rows], abc[key][rows], rtol=1e-3, atol=2e-2)


def test_untrained_model_is_expert_average(cfg, data):
    model = build_model(cfg, data).eval()
    with torch.no_grad():
        output = model(data.x[:4], data.experts[:4], data.deviation[:4], data.floor[:4])
    expected = data.experts[:4].mean(dim=2).maximum(data.floor[:4])
    torch.testing.assert_close(output.mean(dim=1), expected, atol=1e-4, rtol=1e-4)
    assert (output >= data.floor[:4, None] - 1e-5).all(), "negative rain"


def test_yearly_update_sees_only_the_past(cfg, data):
    """The January update of 2020 must not use a case that was still running."""
    cfg = copy.deepcopy(cfg)
    cfg["train"].update(device="cpu", update_epochs=1)
    trainer, used = Trainer(cfg, data, seed=0), []
    trainer.run_epoch = lambda index, optimizer: used.append(index)
    trainer.update(2020)
    assert (data.init[used[0]] + 42 * experts.DAY).max() < np.datetime64("2020-01-01")
    assert data.init[used[0]].min() >= np.datetime64("2017-01-01")


def test_calibration_sees_only_the_past(data):
    """Changing every forecast error that ends after a start date must not change its members,
    and the members must keep the forecast mean."""
    cells, cases = data.india > 0, data.split["train"][-300:]
    pick = lambda field: torch.from_numpy(field[cases][..., cells])
    mean, truth, init = pick(data.forecasts["debias"]), pick(data.truth), data.init[cases]
    mean[:, :, 0] = mean[:, :, 0].clamp(min=0)                                  # as every model does
    members = mean[:, None] + data.deviation[cases][:, :9].cpu()[..., torch.from_numpy(cells)] * torch.from_numpy(data.scale[..., cells])
    row, changed = np.array([250]), truth.clone()
    for week in range(6):
        changed[init + 7 * (week + 1) * experts.DAY > init[250], week] *= 1.5
    for source in ("errors", "fuxi"):
        options = {"source": source, "years": 20, "margin": 45, "members": 9, "unseen_since": 2017}
        run = lambda observed, i: calibrate(mean, members, observed, init, i, data.india[cells], 0, options)
        before, after, late = run(truth, row), run(changed, row), run(changed, np.array([299]))
        assert torch.equal(before, after), f"{source} sees the future"
        assert not torch.equal(run(truth, np.array([299])), late), f"{source} ignores the past"
        torch.testing.assert_close(before.mean(dim=1), mean[row], atol=2e-3, rtol=1e-3)
        assert (before[:, :, :, 0] >= 0).all(), "negative rain"


def test_extremes_see_only_the_past(cfg, data):
    """Changing every event of the start dates since 2022 must not change the 2022 probabilities,
    but it must change later ones. The limits come from splits.train only."""
    cfg = copy.deepcopy(cfg)
    cfg["extremes"].update(networks=1, epochs=2, width=8)
    cases, _ = cases_for("dev", data)
    year = data.init[cases].astype("datetime64[Y]").astype(int) + 1970
    first, last = (np.flatnonzero(year == y)[:5] for y in (2022, 2024))
    events = Events(cfg, data, cases)
    run = lambda: network_probability(cfg, data, cases, np.concatenate([first, last]), events, cfg["train"]["device"])["hot"]
    before = run()
    events.happened = {name: torch.where(torch.from_numpy(year >= 2022)[:, None, None], 1 - y, y) for name, y in events.happened.items()}
    after = run()
    torch.testing.assert_close(before[:5], after[:5], atol=1e-3, rtol=0)
    assert (before[5:] - after[5:]).abs().max() > 0.01


def test_rescale_sees_only_the_past(cfg, data):
    """Changing every observation that was still in the future must not change the factor."""
    cases, _ = cases_for("dev", data)
    mean, changed = weekly(data.forecasts["debias"][cases]), copy.copy(data)
    row = int(np.flatnonzero(data.init[cases] >= np.datetime64("2023-07-01"))[0])
    changed.truth = data.truth.copy()
    for week in range(6):
        changed.truth[data.init + 7 * (week + 1) * experts.DAY > data.init[cases[row]], week] += 30
    before, after = (rescale(mean, "dev", d, cfg["calibration"]) for d in (data, changed))
    np.testing.assert_array_equal(before[: row + 1], after[: row + 1])
    assert not np.array_equal(before[row + 30 :], after[row + 30 :]), "the past is ignored"
    old = data.init[cases] < np.datetime64("2017-01-01")
    np.testing.assert_allclose(before[old], mean[old].clip(min=[[[0]], [[-np.inf]]]), atol=1e-3)


def test_calibration_prefers_unseen_years(data):
    """Late start dates learn their spread only from years FuXi never saw, early ones still
    have a history."""
    init, year = data.init, data.init.astype("datetime64[Y]").astype(int) + 1970
    usable = finished(init, np.arange(len(init)), 20, 45, 2017).numpy()
    assert not usable[:, year >= 2020][:, :, year < 2017].any()
    assert usable[:, (year >= 2005) & (year < 2017)].any(axis=2).all()


def test_crps_matches_definition():
    members, truth = torch.randn(3, 7, 5), torch.randn(3, 5)
    pairs = (members[:, :, None] - members[:, None]).abs().sum(dim=(1, 2)) / (2 * 7 * 6)
    expected = (members - truth[:, None]).abs().mean(dim=1) - pairs
    torch.testing.assert_close(ensemble_crps(members, truth), expected)
    np.testing.assert_allclose(crps(members.numpy(), truth.numpy()), expected, atol=1e-5)


def test_modes_see_only_the_past(cfg):
    """Changing the weather from 2019 on must not change what the modes say for starts up to 1 January 2019."""
    init, use, original = np.array(["2018-07-02", "2019-01-01"], "datetime64[ns]"), ["enso", "iod", "mjo", "bsiso"], xr.open_zarr
    known = modes.regression(cfg, init, ["t2m"], use)
    modes.xr.open_zarr = lambda path: original(path)[["t2m"]].pipe(lambda e: e.where(e.time < np.datetime64("2019-01-01"), e + 50))
    try:
        np.testing.assert_allclose(modes.regression(cfg, init, ["t2m"], use), known, atol=1e-4)
    finally:
        modes.xr.open_zarr = original
    table = modes.read("data", np.array(["2019-01-01"], "datetime64[ns]"), ["bsiso"])
    full = modes.bsiso(Path("data"))
    modes.xr.open_zarr = lambda path: original(path).pipe(lambda e: e.where(e.time < np.datetime64("2019-01-01"), e + 50))
    try:
        np.testing.assert_allclose(modes.bsiso(Path("data"))[:"2019-01-01"], full[:"2019-01-01"], atol=1e-6)
    finally:
        modes.xr.open_zarr = original
    assert np.isfinite(table).all()


def test_splits_do_not_overlap(data):
    last_target = data.init + 42 * experts.DAY
    assert last_target[data.split["train"]].max() < data.init[data.split["val"]].min()
    assert last_target[data.split["val"]].max() < data.init[data.split["test"]].min()
    hidden = np.concatenate([data.split["test"], data.split["final"]])
    assert not np.isin(cases_for("dev", data)[0], hidden).any(), "dev scores touch the test or final years"
    for run in Path("runs").glob("*/config.yaml"):
        splits, now = run_config(run.parent)["splits"], load_config()["splits"]
        assert all(splits[name] == now[name] for name in ("test", "recent", "final")), run


if __name__ == "__main__":
    cfg = load_config()
    with ThreadPoolExecutor(2) as pool:
        raw, data = pool.submit(load_raw, cfg), pool.submit(load_data, copy.deepcopy(cfg))
        raw, data = raw.result(), data.result()
    checks = [
        (test_no_future_leak, (cfg, *raw)), (test_lead_alignment, raw), (test_matches_abc_truth, (cfg, data)),
        (test_untrained_model_is_expert_average, (cfg, data)), (test_splits_do_not_overlap, (data,)),
        (test_yearly_update_sees_only_the_past, (cfg, data)), (test_crps_matches_definition, ()),
        (test_calibration_sees_only_the_past, (data,)), (test_calibration_prefers_unseen_years, (data,)),
        (test_rescale_sees_only_the_past, (cfg, data)),
        (test_extremes_see_only_the_past, (cfg, data)), (test_modes_see_only_the_past, (cfg,)),
    ]
    for check, arguments in checks:
        check(*arguments)
        print("passed", check.__name__, flush=True)
