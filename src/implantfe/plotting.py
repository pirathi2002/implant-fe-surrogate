"""Shared matplotlib style (static PNG figures)."""
import matplotlib as mpl

SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e4e4e4"
SEQ = "Blues"
# plate materials: fixed hue + marker per material (marker = secondary encoding)
MATERIAL_STYLE = {
    "Ti64": dict(color=SERIES[0], marker="o", label="Ti-6Al-4V"),
    "SS316L": dict(color=SERIES[1], marker="s", label="316L SS"),
    "CFPEEK": dict(color=SERIES[2], marker="^", label="CF-PEEK"),
    "Ti64_lattice": dict(color=SERIES[3], marker="D", label="Ti-6Al-4V lattice"),
}


def style():
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": TEXT2,
        "axes.labelcolor": TEXT,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "xtick.color": TEXT2,
        "ytick.color": TEXT2,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "lines.linewidth": 2.0,
        "lines.markersize": 5,
        "font.size": 9,
        "savefig.bbox": "tight",
    })
