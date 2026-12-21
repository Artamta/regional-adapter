"""Diagrams of the final model, at slide size. Run from the repository root:

    python figures/meeting/architecture.py      architecture.png (whole method) and network.png (inside the networks)

Every number follows runs/final_unet and runs/final_fno. The small maps are one real forecast.
"""

from pathlib import Path

import numpy as np
from matplotlib.patches import FancyBboxPatch, Rectangle

from draw import BLUE_RED, CACHE, DAY, INK, PAPER, canvas, draw_map, india_outline, save

FUXI, OBSERVED, EXPERT, NETWORK, FINAL = "#fde3d3", "#e3e6e4", "#d3ebe2", "#d8e7fa", "#12284a"
EDGE = {FUXI: "#f47230", OBSERVED: "#8d9691", EXPERT: "#00856b", NETWORK: "#257de0"}
SOFT, MAPS = "#46505c", Path("data/architecture.npz")
START, WEEK = np.datetime64("2019-05-30"), 1                                     # the forecast in the small maps: its week 2


def example_maps(d):
    """Temperature anomaly of one forecast after every step of the method. [cells]"""
    if not MAPS.exists():
        from data import load_data, weekly
        from evaluate import run_config
        data = load_data(run_config(Path("runs/final_unet")))
        case = np.flatnonzero(data.init.astype("datetime64[D]") == START)[0]
        change = lambda name: (data.forecasts[name] - data.clim)[case : case + 1]
        np.savez(MAPS, **{name: weekly(change(name))[0, WEEK, 1][data.india > 0] for name in ("raw", "debias", "lagged", "persistence")})
    case = np.flatnonzero(d["init"] == START)[0]
    maps = {k: (d[f"field_{k}"] - d["field_clim"])[case, WEEK, 1] for k in ("raw", "ours")}
    return {**np.load(MAPS), "final": maps["ours"], "check": maps["raw"]}


class Board:
    """An empty figure measured in slide pixels, from the top left."""

    def __init__(self, width, height):
        self.size = width, height
        self.figure, self.axis = canvas(width, height, layout="none")
        self.axis.set(position=(0, 0, 1, 1), xlim=(0, width), ylim=(height, 0))
        self.axis.axis("off")

    def box(self, x, y, w, h, fill, title="", body="", size=16.5, lw=2, title_size=19):
        dark = fill == FINAL
        self.axis.add_patch(FancyBboxPatch((x + 9, y + 9), w - 18, h - 18, boxstyle="round,pad=7", fc=fill, ec=EDGE.get(fill, fill), lw=lw))
        self.axis.text(x + 18, y + 14, title, va="top", fontsize=title_size, weight="bold", color="white" if dark else INK)
        self.axis.text(x + 18, y + (46 if title else 14), body, va="top", fontsize=size, linespacing=1.32, color="#dfe7f2" if dark else INK)

    def text(self, x, y, text, size=16.5, ha="center", va="center", **options):
        self.axis.text(x, y, text, ha=ha, va=va, fontsize=size, linespacing=1.3, **options)

    def arrow(self, *points, colour=INK, lw=2.6, head=True):
        """Through the given points, with the head at the last one."""
        x, y = np.array(points, float).T
        if len(points) > 2:
            self.axis.plot(x[:-1], y[:-1], color=colour, lw=lw, solid_capstyle="butt", solid_joinstyle="round", zorder=3)
        self.axis.annotate("", (x[-1], y[-1]), (x[-2], y[-2]), zorder=4,
                           arrowprops=dict(arrowstyle="-|>,head_length=0.55,head_width=0.28" if head else "-", color=colour, lw=lw, shrinkA=0, shrinkB=0))

    def map(self, x, y, size, values, d, outline):
        axis = self.figure.add_axes((x / self.size[0], 1 - (y + size) / self.size[1], size / self.size[0], size / self.size[1]))
        draw_map(axis, values, d, outline, "", BLUE_RED, np.array([-6, -4, -2, -1, -0.5, 0.5, 1, 2, 4, 6]))
        axis.set_facecolor("none")

    def block(self, x, middle, w, h, label, below, fill=NETWORK):
        """A stack of feature maps: height shows the grid, width the channels."""
        self.axis.add_patch(Rectangle((x, middle - h / 2), w, h, fc=fill, ec=EDGE[fill], lw=2, zorder=2))
        self.text(x + w / 2, middle - h / 2 - 14, label, size=16, weight="bold")
        self.text(x + w / 2, middle + h / 2 + 15, below, size=14.5, color=SOFT)


def architecture(d):
    maps, outline = example_maps(d), india_outline(d)
    assert np.allclose(maps["raw"], maps["check"], atol=1e-3)
    b = Board(1664, 760)
    # ---- inputs
    b.box(0, 138, 350, 292, FUXI, "FuXi-S2S forecast", "51 members, 42 days,\nas 6 weekly means\nof 9 variables: rain, 2 m\ntemperature, pressure,\nwind at 3 levels")
    b.map(212, 304, 120, maps["raw"], d, outline)
    b.box(0, 0, 350, 118, OBSERVED, "Recent weather", "ERA5 anomalies of the\nlast two weeks")
    b.box(0, 450, 350, 160, OBSERVED, "Finished forecasts", "Up to 20 years of FuXi\nforecasts and the ERA5\nweather that followed")
    # ---- networks above, experts below
    b.box(440, 0, 500, 258, NETWORK, "10 trained networks", "In: 37 maps for each week\n(FuXi mean and spread, corrected\nforecasts, recent weather, season, place)")
    b.box(462, 152, 218, 88, PAPER, "", "5 × U-Net with\na transformer", size=16)
    b.box(700, 152, 218, 88, PAPER, "", "5 × Fourier\nneural operator", size=16)
    b.box(440, 330, 500, 280, EXPERT, "Simple corrections, no training", "Refitted at every start date. Persistence\nalso uses the recent weather")
    for x, name, label in ((462, "debias", "Debias"), (622, "lagged", "Lagged"), (782, "persistence", "Persistence")):
        b.map(x + 19, 434, 100, maps[name], d, outline)
        b.text(x + 68, 547, label, size=16.5)
    b.text(690, 582, "× 4 smoothing widths = 12 candidate maps", size=16.5, weight="bold")
    # ---- mix, calibration, output
    b.box(1030, 186, 264, 238, NETWORK, "Mix", "At every cell and week:", size=16)
    b.text(1162, 306, "Σ weight × candidate\n+ correction", size=17, weight="bold")
    b.text(1048, 380, "then the average of\nthe 10 networks", size=16, ha="left")
    b.box(1364, 0, 300, 346, NETWORK, "Calibrate", "1. Rescale the anomalies\n    with one factor per week\n    and variable, fitted on\n    finished forecasts\n\n2. Add 51 of our own past\n    errors: same season,\n    only years FuXi was not\n    trained on (2017 on)", size=16)
    b.box(1364, 410, 300, 200, FINAL, "Final forecast", "51 members\n6 weeks\nrain and\ntemperature", size=16)
    b.map(1506, 456, 136, maps["final"], d, outline)
    # ---- flow
    b.arrow((350, 60), (440, 60))
    b.arrow((350, 200), (440, 200))
    b.arrow((350, 384), (440, 384), colour=EDGE[EXPERT])
    b.arrow((350, 530), (440, 530), colour=EDGE[EXPERT])
    b.arrow((690, 330), (690, 258), colour=EDGE[EXPERT])
    b.arrow((940, 130), (1162, 130), (1162, 186))
    b.text(1052, 112, "weights, correction", size=15.5, color=SOFT)
    b.arrow((940, 480), (1162, 480), (1162, 424), colour=EDGE[EXPERT])
    b.text(1052, 500, "12 candidates", size=15.5, color=SOFT)
    b.arrow((1294, 270), (1364, 270))
    b.arrow((1514, 346), (1514, 410))
    b.text(0, 629, "Maps: temperature anomaly in week 2 of the forecast started on 30 May 2019", size=14.5, ha="left", color=SOFT)
    # ---- training
    b.box(0, 650, 1664, 110, "#ffffff", "", "", lw=0)
    b.text(20, 684, "Training", size=19, ha="left", weight="bold")
    b.text(170, 684, "loss = squared error of the mean + CRPS of the members + (1 − ACC), over India only", ha="left")
    b.text(170, 727, "learn on 2002-2016, stop early on 2017-18, then two more epochs every January on the finished years since 2017", ha="left")
    save(b.figure, "architecture")


def network(_):
    b = Board(1664, 760)
    # ---- U-Net with transformer
    b.text(0, 16, "U-Net with a space-time transformer", size=20, ha="left", weight="bold")
    b.text(504, 17, "199,228 weights, 5 copies with different seeds", size=16.5, ha="left", color=SOFT)
    top, mid, low = 150, 280, 396
    b.block(20, top, 74, 135, "37", "27 × 27", fill=EXPERT)
    b.block(250, top, 32, 135, "16", "27 × 27")
    b.block(390, mid, 52, 80, "32", "14 × 14")
    b.block(530, low, 80, 44, "64", "7 × 7")
    b.box(680, low - 58, 300, 116, NETWORK, "Transformer", "2 layers, 4 heads, looks at\n6 weeks × 49 places at once", size=15.5, title_size=17)
    b.block(1050, mid, 52, 80, "32", "14 × 14")
    b.block(1196, top, 32, 135, "16", "27 × 27")
    b.arrow((94, top), (250, top))
    b.text(172, top - 30, "1 × 1 conv", size=15)
    b.text(172, top + 32, "+ week\nembedding", size=15, color=SOFT)
    b.arrow((282, top + 45), (416, top + 45), (416, mid - 62))
    b.text(352, top + 64, "pool", size=15, color=SOFT)
    b.arrow((442, mid + 15), (570, mid + 15), (570, low - 46))
    b.text(508, mid + 34, "pool", size=15, color=SOFT)
    b.arrow((610, low), (680, low))
    b.arrow((980, low), (1076, low), (1076, mid + 66))
    b.text(1030, low + 20, "upsample", size=15, color=SOFT)
    b.arrow((1102, mid), (1212, mid), (1212, top + 96))
    b.text(1158, mid + 20, "upsample", size=15, color=SOFT)
    b.arrow((282, top - 30), (1196, top - 30), colour="#8fbdf0")
    b.text(740, top - 48, "skip connection", size=15, color=SOFT)
    b.arrow((442, mid - 20), (1050, mid - 20), colour="#8fbdf0")
    b.text(740, mid - 38, "skip connection", size=15, color=SOFT)
    b.text(20, 300, "Above a block: number of maps,\nbelow it: grid cells. Each block has\ntwo 3 × 3 convolutions, group norm,\nGELU, dropout and a shortcut", size=15, ha="left", va="top", color=SOFT)
    # ---- neural operator
    y = 618
    b.axis.plot([0, 1240], [482, 482], color="#c9cfcb", lw=1.5)
    b.text(0, 512, "Fourier neural operator", size=20, ha="left", weight="bold")
    b.text(504, 513, "788,764 weights, 5 copies with different seeds", size=16.5, ha="left", color=SOFT)
    b.block(20, y, 74, 108, "37", "27 × 27", fill=EXPERT)
    b.block(196, y, 32, 108, "16", "27 × 27")
    b.arrow((94, y), (196, y))
    b.axis.add_patch(FancyBboxPatch((289, y - 77), 834, 170, boxstyle="round,pad=7", fc="none", ec=EDGE[NETWORK], lw=2, ls=(0, (4, 3))))
    b.text(300, y - 62, "Fourier layer, two in a row", size=16, ha="left", weight="bold")
    b.arrow((228, y - 7), (324, y - 7))
    for x, w, label in ((324, 128, "3-D Fourier\ntransform"), (484, 260, "learned weights for the\n6 × 16 × 8 longest waves"), (776, 128, "transform\nback")):
        b.box(x, y - 42, w, 70, NETWORK, "", "")
        b.text(x + w / 2, y - 7, label, size=15)
    b.box(484, y + 38, 260, 48, NETWORK, "", "")
    b.text(614, y + 62, "1 × 1 × 1 convolution", size=15)
    b.box(970, y - 42, 144, 70, NETWORK, "", "")
    b.text(1042, y - 7, "norm, GELU,\nconvolution", size=15)
    b.arrow((452, y - 7), (484, y - 7))
    b.arrow((744, y - 7), (776, y - 7))
    b.arrow((904, y - 7), (970, y - 7))
    b.arrow((296, y - 7), (296, y + 62), (484, y + 62))
    b.arrow((744, y + 62), (935, y + 62), (935, y - 7), head=False)
    b.text(935, y - 26, "+", size=20, weight="bold")
    b.text(20, 744, "Works on all 6 weeks × 27 × 27 cells at once, padded to 12 × 32 × 32. Each layer adds its result to its input.", size=15, ha="left", color=SOFT)
    b.arrow((1114, y - 7), (1196, y - 7))
    b.block(1196, y, 32, 108, "16", "27 × 27")
    # ---- shared output
    b.box(1330, 100, 334, 580, NETWORK, "Output of each network", "for every week, cell\nand variable:")
    b.arrow((1228, top), (1330, top))
    b.arrow((1228, y), (1330, y))
    b.text(1276, top - 34, "1 × 1\nconv", size=15)
    b.text(1276, y - 34, "1 × 1\nconv", size=15)
    for k, (count, title, text) in enumerate((("12", "candidate weights", "softmax, so they\nsum to 1"), ("1", "correction", "added to the\nweighted mean"),
                                               ("1", "spread factor", "only for the CRPS\nin the loss"))):
        b.text(1376, 296 + 130 * k, count, size=30, weight="bold", color=EDGE[NETWORK])
        b.text(1420, 282 + 130 * k, title, size=17, ha="left", weight="bold")
        b.text(1420, 322 + 130 * k, text, size=15.5, ha="left", color=SOFT)
    save(b.figure, "network")


if __name__ == "__main__":
    fields = dict(np.load(CACHE))
    architecture(fields)
    network(fields)
