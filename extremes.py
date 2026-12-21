"""Probabilities of extreme weeks: heavy rain, dry, hot and cold (defined in evaluate.Events).

    python extremes.py runs/updated_x5 --split dev      -> runs/updated_x5/events_dev.csv

The forecast is the plain average of two probabilities:

    errors    share of the calibrated members of the run beyond the limit (calibrate.py)
    network   a small CNN that is trained on the events themselves. It sees how far the expert mean is
              from the limit, the share of FuXi members beyond it, the season and the place. More
              inputs (winds, pressure, recent weather) made it worse: extremes are too few.

The network learns on splits.train and then, each January, on the finished years FuXi never saw.
Reference: ABC_strong (evaluate.strong_abc) with its own past errors. Every ensemble here has 200 members, so that the Brier
scores are not blurred by the ensemble size.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits

from calibrate import calibrate, forecast_mean, root
from data import LEAD_DAYS, load_config, load_data, weekly
from evaluate import EVENTS, Events, strong_abc
from experts import DAY
from model import build_body

PLACE = ("sin day", "cos day", "lat", "lon", "india")


def inputs(data, cases, events):
    """distance [N, 6, event, cell]: from the limit to the mean of the experts, in units of the usual
    variability, positive when beyond it. maps [N, 6, C, H, W]: what the network sees."""
    cells, clim = events.cells, weekly(data.clim[cases])
    centre = data.experts[cases].cpu().numpy().mean(axis=2) * data.scale + clim
    debiased = torch.from_numpy(weekly(data.forecasts["debias"][cases])[..., cells])
    deviation = data.deviation[cases].cpu()[..., torch.from_numpy(cells)] * torch.from_numpy(data.scale[..., cells])
    beyond = events.probability(debiased[:, None] + deviation)
    rain = data.targets.index("tp") if "tp" in data.targets else None
    centre = root(torch.from_numpy(centre[..., cells]).float(), rain)
    limits, truth = root(events.limits, rain), root(events.truth, rain)
    seen = torch.from_numpy(np.isin(cases, data.split["train"]))
    usual = (truth[seen] - root(torch.from_numpy(clim[..., cells]).float(), rain)[seen]).std(dim=(0, 1))
    usual = usual.clamp(min=0.15 * usual.mean(dim=1, keepdim=True))

    distance = []
    for variable, which, sign in EVENTS.values():
        v = data.targets.index(variable)
        distance.append(sign * (centre[:, :, v] - limits[:, :, which, v]) / usual[v])
    distance = torch.stack(distance, dim=2).clamp(-6, 6)
    maps = torch.zeros(len(cases), 6, 2 * len(EVENTS), *cells.shape)
    maps[..., torch.from_numpy(cells)] = torch.cat([distance / 2, torch.stack(list(beyond.values()), dim=2)], dim=2)
    place = data.x[cases][:, :, [data.channels.index(name) for name in PLACE]].cpu()
    return distance, torch.cat([place.unflatten(1, (6, -1)).mean(dim=2), maps], dim=2)


class EventNet(nn.Module):
    """logit = a + b * distance + CNN, with one a and b per week and event."""

    def __init__(self, channels, cells, width, dropout):
        super().__init__()
        self.cells = torch.from_numpy(cells)
        self.stem = nn.Conv2d(channels, width, 1)
        self.week = nn.Parameter(0.1 * torch.randn(6, width, 1, 1))
        self.body = build_body("cnn", width, 0, 0, dropout, 6, cells.shape)
        self.head = nn.Conv2d(width, len(EVENTS), 1)
        nn.init.zeros_(self.head.weight), nn.init.zeros_(self.head.bias)
        self.a = nn.Parameter(torch.full((6, len(EVENTS), 1), -1.0))
        self.b = nn.Parameter(torch.ones(6, len(EVENTS), 1))

    def forward(self, distance, maps):
        hidden = self.stem(maps.flatten(0, 1)) + self.week.repeat(len(maps), 1, 1, 1)
        return self.a + self.b * distance + self.head(self.body(hidden)).unflatten(0, (len(maps), 6))[..., self.cells]


class EventTrainer:
    def __init__(self, options, distance, maps, happened, weights, cells, device, seed):
        torch.manual_seed(seed)
        self.options, self.device = options, device
        self.fields = [a.to(device) for a in (distance, maps, happened, weights)]
        self.net = EventNet(maps.shape[2], cells, options["width"], options["dropout"]).to(device)

    def optimizer(self, lr):
        slow = [self.net.a, self.net.b]
        rest = [p for p in self.net.parameters() if not any(p is s for s in slow)]
        return torch.optim.AdamW([{"params": rest, "weight_decay": 0.05}, {"params": slow, "lr": 30 * lr, "weight_decay": 0}], lr=lr)

    def run_epoch(self, cases, optimizer=None):
        self.net.train(optimizer is not None)
        cases, total = torch.from_numpy(cases).to(self.device), 0.0
        if optimizer:
            cases = cases[torch.randperm(len(cases), device=self.device)]
        with torch.set_grad_enabled(optimizer is not None):
            for i in cases.split(64):
                distance, maps, happened, weights = (a[i] for a in self.fields)
                error = binary_cross_entropy_with_logits(self.net(distance, maps), happened, reduction="none")
                loss = ((error * weights).sum(dim=(0, 1, 3)) / weights.sum(dim=(0, 1, 3)).clamp(min=1e-6)).mean()
                if optimizer:
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                    optimizer.step()
                total += loss.item() * len(i)
        return total / len(cases)

    def fit(self, train, val):
        optimizer = self.optimizer(self.options["lr"])
        best, best_epoch, state = self.run_epoch(val), 0, copy.deepcopy(self.net.state_dict())
        for epoch in range(1, self.options["epochs"] + 1):
            self.run_epoch(train, optimizer)
            loss = self.run_epoch(val)
            if loss < best:
                best, best_epoch, state = loss, epoch, copy.deepcopy(self.net.state_dict())
            if epoch - best_epoch >= self.options["patience"]:
                break
        self.net.load_state_dict(state)

    def update(self, cases):
        optimizer = self.optimizer(self.options["lr"] / 3)
        for _ in range(self.options["update_epochs"] if len(cases) else 0):
            self.run_epoch(cases, optimizer)

    @torch.no_grad()
    def predict(self, cases):
        self.net.eval()
        distance, maps = self.fields[:2]
        return torch.cat([self.net(distance[i], maps[i]).cpu() for i in torch.from_numpy(cases).to(self.device).split(256)])


def network_probability(cfg, data, cases, rows, events, device):
    """{event: [len(rows), 6, cell]}, each year forecast by networks that saw only finished years."""
    distance, maps = inputs(data, cases, events)
    happened, weights = (torch.stack([field[name] for name in EVENTS], dim=2) for field in (events.happened, events.weights))
    init, options = data.init[cases], cfg["extremes"]
    year = init.astype("datetime64[Y]").astype(int) + 1970
    train, val = (np.flatnonzero(np.isin(cases, data.split[name])) for name in ("train", "val"))
    logits = 0
    for seed in range(options["networks"]):
        trainer = EventTrainer(options, distance, maps, happened, weights, events.cells, device, seed)
        trainer.fit(train, val)
        parts = []
        for y in np.unique(year[rows]):
            finished = init + LEAD_DAYS * DAY < np.datetime64(f"{y}-01-01")
            trainer.update(np.flatnonzero(finished & (year >= cfg["calibration"]["unseen_since"])))
            parts.append(trainer.predict(rows[year[rows] == y]))
        logits = logits + torch.cat(parts) / options["networks"]
    return {name: logits[:, :, k].sigmoid() for k, name in enumerate(EVENTS)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", help="a run, or several joined by + to be averaged")
    parser.add_argument("--name", help="folder in runs/ for the scores, default: the (first) run")
    parser.add_argument("settings", nargs="*", help="such as extremes.networks=3")
    parser.add_argument("--split", default="dev", choices=["dev", "test", "final"])
    args = parser.parse_args()
    now, out = load_config(args.settings), Path("runs") / (args.name or Path(args.runs.split("+")[0]).name)
    cfg, data, cases, rows, mean = forecast_mean(args.runs, args.split, now["calibration"])
    cfg["extremes"], device = now["extremes"], cfg["train"]["device"]
    out.mkdir(exist_ok=True)
    events, cells = Events(cfg, data, cases), data.india > 0

    rain, truth = data.targets.index("tp") if "tp" in data.targets else None, events.truth.numpy()
    options = {**cfg["calibration"], "source": "errors", "members": 200}
    dress = lambda mean: calibrate(mean[..., cells], None, truth, data.init[cases], rows, data.india[cells], rain, options, device)
    ours, abc = dress(mean), dress(strong_abc(cfg, data, args.split))
    fuxi = data.deviation[cases[rows]].cpu().numpy()[..., cells] * data.scale[..., cells] + weekly(data.forecasts["raw"][cases[rows]])[:, None][..., cells]
    fuxi = torch.from_numpy(fuxi).float()
    found = {"ABC_strong": events.probability(abc, rows), "raw": events.probability(fuxi, rows), "errors": events.probability(ours, rows)}

    # The network learns from years FuXi has seen, so it needs them with FuXi's real skill.
    matched = copy.deepcopy(cfg)
    matched["data"]["match_skill"] = True
    if not cfg["data"]["match_skill"]:
        data = load_data(matched)
    found["network"] = network_probability(matched, data, cases, rows, events, device)
    found["errors+network"] = {name: (found["errors"][name] + found["network"][name]) / 2 for name in EVENTS}

    tails = {"raw": events.tail_crps(fuxi, rows), "errors": events.tail_crps(ours, rows)}
    reference = events.tail_crps(abc, rows)
    tables = [events.table(found[name], found["ABC_strong"], rows, (tails[name], reference) if name in tails else None).assign(method=name)
              for name in ("raw", "errors", "network", "errors+network")]
    table = pd.concat(tables).set_index(["event", "weeks", "method"]).sort_index(level=[0, 1], sort_remaining=False)
    table.to_csv(out / f"events_{args.split}.csv", float_format="%.4f")
    np.savez_compressed(out / f"events_{args.split}.npz", index=cases[rows], **{
        f"{method} | {name}": field.numpy().astype(np.float32) for method, by in found.items() for name, field in by.items()})
    print(f"{out.name}, {args.split} years: gain in Brier score over ABC_strong in %\n{table.round(3).to_string()}")


if __name__ == "__main__":
    main()
