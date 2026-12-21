"""Train one model:  python train.py name=my_run model.width=16

Writes to runs/<name>/:
    config.yaml       the exact settings
    log.csv, loss.png loss per epoch
    best.pt, last.pt  best validation epoch, and last epoch (with optimizer)
    scores_val.csv    validation scores next to raw FuXi, the experts and ABC
"""

import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import torch
import yaml

from data import load_config, load_data
from evaluate import predict, score_all, show
from model import build_model

matplotlib.use("Agg")


class Loss:
    """Area-weighted error; each variable is divided by its average variability,
    so rain and temperature count equally."""

    def __init__(self, cfg, data, device):
        area = torch.from_numpy(data.india if cfg["region"] == "india" else data.box)
        scale = torch.from_numpy(data.scale)
        typical = (scale**2 * area).sum(dim=(1, 2), keepdim=True).sqrt()
        self.area, self.scale = area.to(device), (scale / typical).to(device)
        self.kind, self.bias_weight = cfg["loss"], cfg["bias_weight"]

    def __call__(self, prediction, target):
        error = (prediction - target) * self.scale
        if self.kind == "huber":
            pointwise = torch.nn.functional.huber_loss(error, torch.zeros_like(error), reduction="none")
        elif self.kind == "mse":
            pointwise = error**2
        else:
            raise ValueError(f"unknown loss: {self.kind}")
        loss = (pointwise * self.area).sum(dim=(-2, -1)).mean()
        if self.bias_weight:
            loss = loss + self.bias_weight * (error.mean(dim=0) ** 2 * self.area).sum(dim=(-2, -1)).mean()
        return loss


def run_epoch(model, data, index, loss_fn, batch_size, optimizer=None):
    """One pass over `index`; trains if an optimizer is given."""
    model.train(optimizer is not None)
    total = 0.0
    with torch.set_grad_enabled(optimizer is not None):
        for i in index.split(batch_size):
            prediction = model(data.x[i], data.experts[i])
            loss = loss_fn(prediction, data.y[i])
            if optimizer:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            total += loss.item() * len(i)
    return total / len(index)


def plot_loss(log, path):
    axis = log.plot(x="epoch", y=["train", "val"], figsize=(6, 4), ylabel="loss", grid=True)
    axis.figure.savefig(path, dpi=120, bbox_inches="tight")
    matplotlib.pyplot.close(axis.figure)


def train(cfg):
    run = Path("runs") / cfg["name"]
    if (run / "best.pt").exists():
        raise SystemExit(f"{run} already exists: choose another name")
    run.mkdir(parents=True, exist_ok=True)
    (run / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    options, device = cfg["train"], cfg["train"]["device"]
    torch.manual_seed(options["seed"])
    data = load_data(cfg)
    data.x, data.experts, data.y = (a.to(device) for a in (data.x, data.experts, data.y))
    model = build_model(cfg, data).to(device)
    print(f"{cfg['name']}: {sum(p.numel() for p in model.parameters()):,} parameters, {len(data.channels)} channels")

    loss_fn = Loss(options, data, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=options["lr"], weight_decay=options["weight_decay"])
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, options["epochs"])
    train_index, val_index = (torch.from_numpy(data.split[s]) for s in ("train", "val"))

    # Epoch 0 is the untrained model, i.e. the average of the experts.
    val = run_epoch(model, data, val_index, loss_fn, options["batch_size"])
    log, best = [{"epoch": 0, "train": np.nan, "val": val, "seconds": 0.0}], val
    best_epoch = 0
    torch.save({"model": model.state_dict(), "epoch": 0, "val": val}, run / "best.pt")

    for epoch in range(1, options["epochs"] + 1):
        started = time.time()
        shuffled = train_index[torch.randperm(len(train_index))]
        fit = run_epoch(model, data, shuffled, loss_fn, options["batch_size"], optimizer)
        val = run_epoch(model, data, val_index, loss_fn, options["batch_size"])
        schedule.step()
        log.append({"epoch": epoch, "train": fit, "val": val, "seconds": time.time() - started})
        pd.DataFrame(log).to_csv(run / "log.csv", index=False, float_format="%.5f")
        if val < best:
            best, best_epoch = val, epoch
            torch.save({"model": model.state_dict(), "epoch": epoch, "val": val}, run / "best.pt")
        print(f"epoch {epoch:3d}  train {fit:.4f}  val {val:.4f}  best {best:.4f} (epoch {best_epoch})", flush=True)
        if epoch - best_epoch >= options["patience"]:
            break

    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch}, run / "last.pt")
    plot_loss(pd.DataFrame(log), run / "loss.png")

    model.load_state_dict(torch.load(run / "best.pt")["model"])
    table = score_all(cfg, data, {cfg["name"]: predict(model, data, data.split["val"], device)}, "val")
    table.to_csv(run / "scores_val.csv", index=False, float_format="%.5f")
    show(table)


if __name__ == "__main__":
    train(load_config(sys.argv[1:]))
