"""figure_style.py  --  one place for the look of every Chapter 4 figure.

Imported by `36_figures.py`.

WHY A SHARED MODULE. The figures that went into the paper draft were drawn by
four different scripts at four different times, and it showed: three palettes,
three font sizes, and the same model configuration drawn in a different colour
in each figure. Everything that decides how a figure looks lives here instead,
so a reader who learns that blue means the ranking configuration on one page
can rely on it on the next.

THE PALETTE IS CHECKED, NOT CHOSEN BY EYE. `validate_palette.py` runs the
lightness, chroma, colour-vision-deficiency, normal-vision and contrast checks
over every palette defined below, under the all-pairs rule that applies to
line and scatter plots. Changing a colour here means re-running that script.

THREE COLOURS, DELIBERATELY. The all-pairs rule cannot be met past about three
categorical hues, which is why the trade-off figure draws its eighteen
configurations as one neutral cloud and reserves colour for the three the
paper reports. The earlier version of that figure cycled eighteen hues and was
unreadable; the fix is fewer colours, not better ones.

PRINTED SIZE. `figsize` is set to the width the figure is actually printed at,
taken from the \\includegraphics fraction in Chapter4.tex against a 6.0 inch
text block, and saved at 300 dpi. A figure drawn at some other size and scaled
by LaTeX has the wrong font size on the page and wastes file size on pixels
that cannot be seen; both were true of the figures this set replaces.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- dimensions
TEXTWIDTH_IN = 6.0          # \textwidth of the paper class, from main.log
DPI = 300

# printed width as a fraction of \textwidth, one entry per figure
WIDTH_FRAC = {
    "tradeoff": 0.86,
    "external73": 0.95,
    "novel44": 0.72,
    "ig_substructures": 0.78,
    "shap_beeswarm": 0.74,
}

# ------------------------------------------------------------------- colours
# Categorical slots 1, 2 and 3 of the validated reference palette, in fixed
# order. These three clear the all-pairs colour-vision checks; a fourth would
# not, which is the reason nothing in this figure set encodes more than three
# categories by colour alone.
CONFIG_HEXES = ["#2a78d6", "#eb6834", "#1baf7a"]
CONFIG_ORDER = ["ranking", "accuracy", "balanced"]
CONFIG_COLOR = dict(zip(CONFIG_ORDER, CONFIG_HEXES))

# How the three configurations are named on every axis, legend and annotation.
# These are the paper's words. The internal run tags never appear in a figure.
def cap(s):
    """First character upper, rest untouched.

    [ADDED]. Figure labels are sentence case; the configuration
    names are stored lowercase because the paper also sets them inside its own
    sentences, so the capital is applied where a label is drawn and not in the
    dictionary.
    """
    return s[:1].upper() + s[1:]


CONFIG_LABEL = {
    "ranking":  "ranking configuration",
    "accuracy": "accuracy configuration",
    "balanced": "balanced configuration",
}
CONFIG_BLEND = {"ranking": "graph only",
                "accuracy": "25% tabular",
                "balanced": "50-50"}

# Redundant encoding, so the figures survive a greyscale print and a reader
# who cannot separate the hues.
CONFIG_MARKER = {"ranking": "o", "accuracy": "s", "balanced": "^"}
CONFIG_DASH = {"ranking": (None, None), "accuracy": (4, 1.6),
               "balanced": (1.4, 1.4)}

# The three compound series of the novel set. Only ever used where the three
# configurations are not also colour-encoded, so no figure carries six hues.
SERIES_HEXES = ["#2a78d6", "#eb6834", "#1baf7a"]
SERIES_ORDER = ["quinolinone", "triazole-thione", "bromoisatin hydrazone"]
SERIES_COLOR = dict(zip(SERIES_ORDER, SERIES_HEXES))

# The six families the eighteen configurations fall into. Kept for the
# family-faceted variant of the trade-off figure, where each family gets its
# own panel and therefore never shares an axis with another family's hue.
FAMILY_HEXES = ["#2a78d6", "#eb6834", "#1baf7a"]

# Ink and furniture. Text never wears a series colour.
INK = "#1a1a19"
INK_SOFT = "#52514e"
INK_FAINT = "#8a8882"
GRID = "#d8d7d2"
CLOUD = "#b8b7b1"          # the eighteen configurations, drawn as context
SURFACE = "#ffffff"
REFERENCE = "#52514e"      # the previous model of record


def use(base_fontsize=7.2):
    """Set the rcParams every figure in this set shares."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        # [REWRITTEN]: serif -> sans-serif, on the
        # The serif face read badly at figure sizes and did not match the two
        # hero panels, which matplotlib had already drawn in a sans face.
        # DejaVu Sans is the fallback because it ships with matplotlib, so the
        # figures redraw identically on a machine without Arial.
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": base_fontsize,
        "axes.titlesize": base_fontsize + 0.8,
        "axes.labelsize": base_fontsize + 0.3,
        "xtick.labelsize": base_fontsize - 0.4,
        "ytick.labelsize": base_fontsize - 0.4,
        "legend.fontsize": base_fontsize - 0.4,
        "axes.edgecolor": INK_SOFT,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "legend.frameon": False,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "lines.solid_capstyle": "round",
    })


def figsize(key, aspect):
    """Width the figure is printed at, times the aspect ratio for the height."""
    w = TEXTWIDTH_IN * WIDTH_FRAC[key]
    return (w, w * aspect)


def tidy(ax, grid_axis="both"):
    ax.grid(True, axis=grid_axis, lw=0.5, color=GRID, zorder=0)
    ax.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    return path
