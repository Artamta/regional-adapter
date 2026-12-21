"""Does it matter whether a forecast is calibrated on years the AI model was trained on?

    python leak.py --split test        -> results_leak_test.md

Every forecast gets its own past errors as members (calibrate.py), taken from two-year histories of
equal size: 2013-14 and 2015-16 (FuXi was trained on them) and 2017-18 (never seen). Newer years
could be better only because they are recent. So 2015-16 is also compared with 2013-14, and
climatology, which does not use FuXi, is the control.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from calibrate import calibrate, ensemble_crps, forecast_mean
from data import load_config, weekly
from evaluate import load_abc

SEEN_EARLY, SEEN, UNSEEN = (2013, 2014), (2015, 2016), (2017, 2018)


def score(mean, years, data, cases, rows, device):
    """CRPS [n, 6, V] over India when the members come from the errors of `years` only."""
    cells, year = data.india > 0, data.init[cases].astype("datetime64[Y]").astype(int) + 1970
    use = np.flatnonzero(((year >= years[0]) & (year <= years[1])) | np.isin(np.arange(len(cases)), rows))
    truth = weekly(data.truth[cases])[..., cells]
    observed, history = torch.as_tensor(truth[rows]).float().to(device), truth.copy()
    history[rows] = np.nan                                   # the scored forecasts are never history
    options = {**load_config()["calibration"], "source": "errors", "unseen_since": 1900}
    members = calibrate(np.nan_to_num(mean[use][..., cells]), None, history[use], data.init[cases][use],
                        np.searchsorted(use, rows), data.india[cells], data.targets.index("tp"), options, device)
    weights = torch.from_numpy(data.india[cells])
    return torch.cat([ensemble_crps(m, t).cpu() @ weights for m, t in zip(members.split(64), observed.split(64))]).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", nargs="?", default="runs/final_unet+runs/final_fno")
    parser.add_argument("--split", default="test", choices=["recent", "test"])
    args = parser.parse_args()
    options = {**load_config()["calibration"], "rescale": 0}
    cfg, data, cases, rows, ours = forecast_mean(args.runs, args.split, options)
    abc = load_abc(cfg, data, cases)
    known = np.isfinite(abc[rows][..., data.india > 0]).all(axis=-1)
    year, n = data.init[cases[rows]].astype("datetime64[Y]"), len(rows)
    starts = np.random.default_rng(0).integers(0, n, size=(2000, n // 13 + 1))
    draws = ((starts[..., None] + np.arange(13)) % n).reshape(2000, -1)[:, :n]

    def gain(a, b, sample):
        mean = lambda x: np.nanmean(np.where(known, x, np.nan)[sample], axis=0)
        change = 100 * (1 - mean(a) / mean(b))
        return np.array([change[weeks, v].mean() for v in (0, 1) for weeks in (slice(0, 2), slice(2, 6))])

    lines = [f"# Error histories from seen and unseen years, {args.split} years, India", "",
             "CRPS gain in %, [95% interval], years won. Bold: the interval excludes zero.", "",
             "| forecast | history | tp W1-2 | tp W3-6 | t2m W1-2 | t2m W3-6 |", "|---|---|---|---|---|---|"]
    forecasts = {"climatology (no FuXi)": weekly(data.clim[cases]), "debiased FuXi": weekly(data.forecasts["debias"][cases]),
                 "ABC": abc, "our model": ours}
    for name, mean in forecasts.items():
        crps = {years: score(mean, years, data, cases, rows, cfg["train"]["device"]) for years in (SEEN_EARLY, SEEN, UNSEEN)}
        for new, old, label in ((SEEN, SEEN_EARLY, "2015-16 vs 2013-14: only newer"), (UNSEEN, SEEN, "2017-18 vs 2015-16: unseen")):
            value = gain(crps[new], crps[old], slice(None))
            low, high = np.percentile([gain(crps[new], crps[old], s) for s in draws], [2.5, 97.5], axis=0)
            won = np.sum([gain(crps[new], crps[old], year == y) > 0 for y in np.unique(year)], axis=0)
            text = [f"{'**' if l * h > 0 else ''}{v:+.1f}{'**' if l * h > 0 else ''} [{l:+.1f}, {h:+.1f}] {w}/{len(np.unique(year))}"
                    for v, l, h, w in zip(value, low, high, won)]
            lines.append(f"| {name} | {label} | " + " | ".join(text) + " |")
    Path(f"results_leak_{args.split}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
