# experiments/jact_style.py
"""Figure style of the paper (Springer journal, small page format).

Rules, from the journal's artwork guidelines and from figures published
in JACT (computational topology papers, 2024 to 2026):

  size     final width 119 mm at most, height 195 mm at most; drawn at
           final size and included without scaling
  type     one size throughout (8.5 pt, ticks 8 pt), Computer Modern to
           match the text; short symbols in the figure, explanations in
           the caption; no titles inside the figure
  lines    0.3 pt at least; axes 0.6 pt, data 1.0 pt
  axes     closed box, ticks inward on all four sides, no grid
           (the pgfplots look common in JACT)
  colour   readable in greyscale: fills differ in lightness, lines also
           differ in dash pattern or marker; coloured text has contrast
           4.5:1 or more on white
  panels   lowercase bold letters a, b, c at the upper left
  output   vector PDF with embedded Type 1 fonts, PNG preview

Use:  with jact_style.style(): ...   (leaves global rcParams alone)
"""
from __future__ import annotations
import contextlib
import shutil

import matplotlib.pyplot as plt

MM = 1 / 25.4
FULL_W = 119 * MM          # JACT figure width, small-sized journals
MAX_H = 195 * MM
FS = 8.5                    # one type size
FS_TICK = 8.0

# greys (TikZ-like): ink, then four fill levels
INK = "#000000"
G_DARK = "#4D4D4D"
G_MID = "#8C8C8C"
G_LIGHT = "#C8C8C8"
G_FILL = "#E3E3E3"

# accents; fills keep the hues of Figure 1, text uses the dark variants
# (contrast on white >= 4.5:1)
BLUE = "#0072B2"           # kappa, Inc            contrast 5.2
ORANGE = "#E69F00"         # Gamma (fill only)     grey level 173
GREEN = "#009E73"          # Delta (fill only)     grey level 139
VERM = "#D55E00"           # GUDHI (lines only)
ORANGE_T = "#8A5A00"       # contrast 5.9
GREEN_T = "#007A5A"        # contrast 5.3
VERM_T = "#B34700"         # contrast 5.5
GREY_T = "#666666"         # contrast 5.7
BLUE_L = "#99C7E0"         # raw traces behind a blue mean
VERM_L = "#EEBF99"         # raw traces behind a vermillion mean


def _usetex() -> bool:
    return bool(shutil.which("latex") and shutil.which("dvipng"))


def rc() -> dict:
    tex = _usetex()
    d = {
        "text.usetex": tex,
        "text.latex.preamble": r"\usepackage{amsmath}\usepackage{amssymb}",
        "font.family": "serif",
        "font.serif": ["Computer Modern Roman", "cmr10"],
        "mathtext.fontset": "cm",
        "axes.formatter.use_mathtext": True,
        "font.size": FS,
        "axes.labelsize": FS,
        "axes.titlesize": FS,
        "legend.fontsize": FS,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "axes.linewidth": 0.6,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.labelpad": 2.5,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "xtick.minor.size": 1.6,
        "ytick.minor.size": 1.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.minor.width": 0.45,
        "ytick.minor.width": 0.45,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "lines.linewidth": 1.0,
        "lines.markersize": 3.5,
        "patch.linewidth": 0.6,
        "hatch.linewidth": 0.6,
        "legend.frameon": False,
        "legend.handlelength": 2.2,
        "axes.grid": False,
        "pdf.fonttype": 42,
        "savefig.dpi": 600,
        "figure.dpi": 150,
    }
    return d


@contextlib.contextmanager
def style():
    with plt.rc_context(rc()):
        yield


def bold(s: str) -> str:
    return r"\textbf{%s}" % s if plt.rcParams["text.usetex"] else s


def panel(ax, letter: str, dx_mm: float = 9.0):
    """Bold lowercase panel letter left of the axes, its top level with
    the top of the frame (clear of tick labels and axis labels)."""
    fig = ax.figure
    ax.apply_aspect()
    pos = ax.get_position()
    w_mm = fig.get_size_inches()[0] * 25.4
    x = max(0.004, pos.x0 - dx_mm / w_mm)
    fig.text(x, pos.y1, bold(letter), ha="left", va="top",
             fontsize=FS + 0.5, fontweight="bold")


def panel_fig(fig, letter: str, x: float, y: float):
    """Panel letter at figure coordinates (for panels without axes)."""
    fig.text(x, y, bold(letter), ha="left", va="top", fontsize=FS + 0.5,
             fontweight="bold")


def save(fig, outdir, name: str):
    fig.savefig(outdir / f"{name}.pdf")
    fig.savefig(outdir / f"{name}.png", dpi=300)
    plt.close(fig)
