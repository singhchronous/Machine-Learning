"""One plotting style for every figure in the notebooks, report and app."""
import matplotlib as mpl
import matplotlib.pyplot as plt

# Categorical slots in fixed order (validated palette: blue, orange, aqua, yellow, magenta, green, violet, red)
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e6e6e6"
SEQ = "Blues"


def apply():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
        "font.size": 10, "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.labelcolor": TEXT2, "axes.edgecolor": "#bbbbbb", "axes.linewidth": 0.8,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.axisbelow": True, "xtick.color": TEXT2, "ytick.color": TEXT2,
        "lines.linewidth": 2, "axes.prop_cycle": mpl.cycler(color=C),
        "legend.frameon": False, "text.color": TEXT,
    })


apply()
