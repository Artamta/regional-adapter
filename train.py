"""Train models.

    python train.py name=my_run model.width=16         one run, settings from config.yaml
    python train.py experiments.yaml architecture      a group of runs, one after the other

Each run writes to runs/<name>/:
    config.yaml         the exact settings
    log.csv, loss.png   loss per epoch
    model.pt            weights: {first forecast year: [one state dict per network]}
    prediction.npz      corrected forecasts for 2017-2026
    scores_dev.csv      scores on all years except the test years
"""

import copy
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

from calibrate import ensemble_crps
from data import LEAD_DAYS, load_config, load_data, weekly
from evaluate import Scorer
from experts import DAY
from model import build_model
from modes import add_modes

matplotlib.use("Agg")


class Loss:
    """Area-weighted error; each variable is divided by its average variability,
    so rain and temperature count equally."""

    def __init__(self, cfg, data, device):
        area = torch.from_numpy(data.india if cfg["region"] == "india" else data.box).float()
        scale = torch.from_numpy(data.scale).float()
        typical = (scale**2 * area).sum(dim=(1, 2), keepdim=True).sqrt()
        self.area, self.scale, self.kind = area.to(device), (scale / typical).to(device), cfg["loss"]
        self.acc_weight = cfg["acc_weight"]

    def __call__(self, members, target):
        members, target = members * self.scale, target * self.scale
        if self.kind == "crps":
            pointwise = ensemble_crps(members, target)
        elif self.kind == "mse+crps":               # mse sets the mean, crps the spread
            pointwise = (members.mean(dim=1) - target) ** 2 + ensemble_crps(members, target)
        elif self.kind == "mse":
            pointwise = (members.mean(dim=1) - target) ** 2
        elif self.kind == "huber":
            pointwise = torch.nn.functional.huber_loss(members.mean(dim=1), target, reduction="none")
        else:
            raise ValueError(f"unknown loss: {self.kind}")
        loss = (pointwise * self.area).sum(dim=(-2, -1)).mean()
        if self.acc_weight:
            loss = loss + self.acc_weight * (1 - self.pattern_correlation(members.mean(dim=1), target)).mean()
        return loss

    def pattern_correlation(self, mean, target):
        """Anomaly correlation over the map, as in evaluate.py. [B, 6, V]"""
        total = lambda a: (a * self.area).sum(dim=(-2, -1))
        return total(mean * target) / (total(mean**2) * total(target**2) + 1e-8).sqrt()


class Trainer:
    def __init__(self, cfg, data, seed):
        self.cfg, self.data, self.options = cfg, data, cfg["train"]
        self.device = self.options["device"]
        torch.manual_seed(seed)
        self.model = build_model(cfg, data).to(self.device)
        self.loss = Loss(self.options, data, self.device)
        self.with_members = cfg["model"]["members"] != "none"

    def forward(self, i, sample=None):
        """Corrected members of start dates i; `sample` picks random members."""
        d, to = self.data, lambda a: a[i.to(a.device)].to(self.device)
        if not self.with_members:
            deviation = to(d.deviation[:, :1]) * 0
        elif sample and sample < d.deviation.shape[1]:
            chosen = torch.randperm(d.deviation.shape[1])[:sample]
            deviation = to(d.deviation)[:, chosen]
        else:
            deviation = to(d.deviation)
        return self.model(to(d.x), to(d.experts), deviation, to(d.floor))

    def run_epoch(self, index, optimizer=None):
        """One pass over `index`; trains if an optimizer is given."""
        self.model.train(optimizer is not None)
        if optimizer:
            index = index[torch.randperm(len(index))]
        total = 0.0
        with torch.set_grad_enabled(optimizer is not None):
            for i in index.split(self.options["batch_size"]):
                members = self.forward(i, self.options["sample_members"])
                loss = self.loss(members, self.data.y[i.to(self.data.y.device)].to(self.device))
                if optimizer:
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                total += loss.item() * len(i)
        return total / len(index)

    def optimizer(self, lr):
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=self.options["weight_decay"])

    def fit(self):
        """Train on splits.train and keep the best validation epoch. Epoch 0 = the experts."""
        optimizer = self.optimizer(self.options["lr"])
        train, val = (torch.from_numpy(self.data.split[s]) for s in ("train", "val"))
        best = self.run_epoch(val)
        log, best_epoch, state = [{"epoch": 0, "train": np.nan, "val": best}], 0, copy.deepcopy(self.model.state_dict())
        for epoch in range(1, self.options["epochs"] + 1):
            log.append({"epoch": epoch, "train": self.run_epoch(train, optimizer), "val": self.run_epoch(val)})
            if log[-1]["val"] < best:
                best, best_epoch, state = log[-1]["val"], epoch, copy.deepcopy(self.model.state_dict())
            if epoch - best_epoch >= self.options["patience"]:
                break
        self.model.load_state_dict(state)
        return pd.DataFrame(log), best_epoch

    def update(self, year):
        """Continue on the years from `update_from` whose target weeks ended before `year`."""
        first = np.datetime64(f"{self.options['update_from']}-01-01")
        last = np.datetime64(f"{year}-01-01")
        init = self.data.init
        index = torch.from_numpy(np.flatnonzero((init >= first) & (init + LEAD_DAYS * DAY < last)))
        optimizer = self.optimizer(self.options["update_lr"])
        for _ in range(self.options["update_epochs"] if len(index) else 0):
            self.run_epoch(index, optimizer)

    @torch.no_grad()
    def predict(self, index):
        """Corrected members, as anomaly / scale. [len(index), M, 6, V, H, W]"""
        self.model.eval()
        size = 4 if self.cfg["model"]["members"] == "each" else 32
        return torch.cat([self.forward(i).cpu() for i in torch.from_numpy(index).split(size)])


def mean_and_crps(members, data, index):
    """Ensemble mean and CRPS in physical units, both [len(index), 6, V, H, W]."""
    mean = members.mean(dim=1).numpy() * data.scale + weekly(data.clim[index])
    if members.shape[1] == 1:
        return mean.astype(np.float32), None
    crps = [ensemble_crps(m, y) for m, y in zip(members.split(64), data.y[index].cpu().split(64))]
    return mean.astype(np.float32), (torch.cat(crps).numpy() * data.scale).astype(np.float32)


def plot_loss(log, path):
    axis = log.plot(x="epoch", y=["train", "val"], figsize=(6, 4), ylabel="loss", grid=True)
    axis.figure.savefig(path, dpi=120, bbox_inches="tight")
    matplotlib.pyplot.close(axis.figure)


def train(cfg, data, scorer):
    started, run = time.time(), Path("runs") / cfg["name"]
    if (run / "prediction.npz").exists():
        print(f"{run} exists, skipped", flush=True)
        return
    seeds = range(cfg["train"]["seed"], cfg["train"]["seed"] + cfg["train"]["networks"])
    trainers = [Trainer(cfg, data, seed) for seed in seeds]
    logs, best_epochs = zip(*(trainer.fit() for trainer in trainers))

    # Forecast one year at a time, learning from the finished years in between.
    years = data.init.astype("datetime64[Y]").astype(int) + 1970
    weights, indices, means, crps = {}, [], [], []
    for year in range(2017, years.max() + 1):
        index = np.flatnonzero(years == year)
        members = 0
        for trainer in trainers:
            trainer.update(year)
            members = members + trainer.predict(index) / len(trainers)
        mean, crps_field = mean_and_crps(members, data, index)
        indices.append(index), means.append(mean), crps.append(crps_field)
        weights[year] = [{k: v.cpu().clone() for k, v in t.model.state_dict().items()} for t in trainers]

    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    pd.concat([log.assign(seed=seed) for seed, log in zip(seeds, logs)]).to_csv(run / "log.csv", index=False, float_format="%.5f")
    plot_loss(logs[0], run / "loss.png")
    torch.save(weights if cfg["train"]["update_epochs"] else {2017: weights[2017]}, run / "model.pt")
    extra = {"crps": np.concatenate(crps)} if crps[0] is not None else {}
    np.savez(run / "prediction.npz", index=np.concatenate(indices), mean=np.concatenate(means), **extra)

    table = scorer.score_run(run, "dev").groupby(["variable", "method"])[["rmse", "crps", "acc"]].mean()
    gain = lambda v, m: 100 * (1 - table.loc[(v, cfg["name"]), m] / table.loc[(v, "ABC"), m])
    text = "  ".join(f"{v} rmse {gain(v, 'rmse'):+.1f}% crps {gain(v, 'crps'):+.1f}%" for v in data.targets)
    print(f"{cfg['name']:24s} best epoch {np.median(best_epochs):2.0f}  gain over ABC: {text}  ({time.time() - started:.0f} s)", flush=True)


def main(arguments):
    if arguments[0].endswith(".yaml"):
        groups = yaml.safe_load(Path(arguments[0]).read_text())
        runs = [[f"name={name}", *text.split()] for group in arguments[1:] for name, text in groups[group].items()]
    else:
        runs = [arguments]
    if len({cfg[0] for cfg in runs}) < len(runs):
        raise SystemExit("two runs have the same name")
    loaded = None
    for overrides in runs:
        cfg = load_config(overrides)
        key = json.dumps([cfg["data"], cfg["experts"], cfg["splits"], cfg["paths"], cfg["modes"]])
        if key != loaded:                            # reuse the data between runs
            data, loaded = add_modes(load_data(cfg), cfg), key
            for name in ("x", "experts", "y", "deviation", "floor"):
                field = getattr(data, name)
                if field.nbytes < 6e9:               # daily inputs are too big for a shared GPU
                    setattr(data, name, field.to(cfg["train"]["device"]))
            scorer = Scorer(cfg, data)
        train(cfg, data, scorer)


if __name__ == "__main__":
    main(sys.argv[1:])
