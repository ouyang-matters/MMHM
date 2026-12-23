# experiments/plots_redo.py
"""Paper figures from results/REDO_bench/. Vector PDF output.

Run:  python -m experiments.plots_redo [--outdir DIR]

The figures read the stored CSV files; two per-step cascade files are
recomputed (deterministic) if they are missing. Text is set with LaTeX when
latex and dvipng are installed.

  fig_concept     from an edit to its rebuild (schematic)
  fig_geometry    a membrane deletion (schematic)
  fig_decomp      per-event exposure on the three-port sphere
  fig_locality    cost against the edit size
  fig_repr        dependency representations on identical streams
  fig_doublegyre  the flow workload
  fig_starpath    dependency storage of the star and the path
  fig_growth      1,000 steps of Growth
  fig_scaling, fig_prediction    not in the paper
"""
from __future__ import annotations
import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
RES = ROOT / "results" / "REDO_bench"

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from experiments import jact_style as J

# Okabe-Ito, colour-blind safe. One colour+marker per method everywhere.
C_INC = "#0072B2"      # blue
C_GUDHI = "#D55E00"    # vermillion
C_STATIC = "#666666"   # grey
C_RECENCY = "#009E73"  # green

plt.rcParams.update({
    "font.size": 9,
    "font.family": "serif",
    "mathtext.fontset": "cm",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "pdf.fonttype": 42,
})


# ------------------------------------------------------------------ data
def read_summary():
    rows = {}
    with open(RES / "summary.csv", newline="") as f:
        for r in csv.DictReader(f):
            rows[(r["problem"], r["method"], r["steps"])] = r
    return rows


def ensure_cascade_csvs():
    """Deterministic per-step cascade dumps (fixed dataset seeds)."""
    p3 = RES / "persteps_P3_default_cascades.csv"
    if not p3.exists():
        from experiments.theory_checks import _run_workload
        c0, _, e0, k0, _ = _run_workload(
            "datasets.P3_dual_forest_cavity", None, 263, "mmhm_r")
        c1, _, _, _, _ = _run_workload(
            "datasets.P3_dual_forest_cavity", None, 263, "mmhm_r_recency")
        seen, first = set(), []
        for key in k0:
            if key and key not in seen:
                seen.add(key)
                first.append(1)
            else:
                first.append(0)
        with open(p3, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "edit", "cascade_default",
                        "cascade_recency", "first_removal"])
            for i, (e, a, b, fr) in enumerate(zip(e0, c0, c1, first)):
                w.writerow([i, e, a, b, fr])

    p2 = RES / "persteps_P2_default_cascades.csv"
    if not p2.exists():
        import importlib
        from experiments.bench_redo import METHODS
        pkg = importlib.import_module("datasets.P2_adaptive_refinement")
        upd = importlib.import_module("datasets.P2_adaptive_refinement.updates")
        cfg = pkg.load_cfg(None)
        K_gen = pkg.make_initial_complex(cfg)
        ops = upd.make_update_sequence(K_gen, cfg)
        K = pkg.make_initial_complex(cfg)
        algo = METHODS["mmhm_r"]()
        algo.init(K)
        eng = algo.engine
        with open(p2, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["step", "cascade", "live_top_cols"])
            for i, op in enumerate(ops):
                if i >= 250:
                    break
                algo.update(op)
                w.writerow([i, eng.last_cascade, eng.reducers[eng.d].n_cols])
    return p3, p2


def read_csv_cols(path, cols, as_float=True):
    out = {c: [] for c in cols}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            for c in cols:
                out[c].append(float(r[c]) if as_float else r[c])
    return [np.asarray(out[c]) for c in cols]


def rolling(x, w):
    """Centered rolling mean, window w (shrinks at the edges)."""
    x = np.asarray(x, dtype=float)
    out = np.empty_like(x)
    h = w // 2
    for i in range(len(x)):
        out[i] = x[max(0, i - h):min(len(x), i + h + 1)].mean()
    return out


# ------------------------------------------------------------ fig 1
def fig_scaling(outdir):
    s = read_summary()
    F = np.array([1280, 5120, 20480])
    probs = ["P3_default", "P3_medium", "P3_large"]

    def series(method):
        m = [float(s[(p, method, st)]["ms_per_step_mean"])
             for p, st in zip(probs, ["263", "69", "130"])]
        sd = [float(s[(p, method, st)]["ms_per_step_sd"])
              for p, st in zip(probs, ["263", "69", "130"])]
        return np.array(m), np.array(sd)

    fig, ax = plt.subplots(figsize=(4.0, 2.9))
    specs = [("static", C_STATIC, "s", "Static"),
             ("gudhi", C_GUDHI, "^", "GUDHI"),
             ("mmhm_r", C_INC, "o", "Inc")]
    for method, color, marker, label in specs:
        y, sd = series(method)
        ax.errorbar(F, y, yerr=sd, color=color, marker=marker, ms=4,
                    lw=1.1, capsize=2, zorder=3)
        ax.annotate(label, (F[-1] * 1.12, y[-1]), color=color,
                    va="center", fontsize=9)
    # fitted slope for Inc over the measured range
    y, _ = series("mmhm_r")
    slope, b = np.polyfit(np.log10(F), np.log10(y), 1)
    xf = np.array([F[0] * 0.85, F[-1] * 1.15])
    ax.plot(xf, 10 ** (b + slope * np.log10(xf)), ls="--", lw=0.8,
            color=C_INC, alpha=0.55, zorder=2)
    ax.annotate(rf"slope $\approx$ {slope:.2f}",
                (F[1], y[1] * 0.42), color=C_INC, fontsize=8, ha="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(F, [f"{v:,}" for v in F])
    ax.set_xlim(F[0] * 0.75, F[-1] * 2.1)
    ax.set_xlabel(r"faces $|F|$ (Ports-$S^2$)")
    ax.set_ylabel("per-step cost, ms")
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(outdir / "fig_scaling.pdf")
    plt.close(fig)
    return slope


# ------------------------------------------------------------ fig growth
def fig_growth(outdir):
    """Growth workload over 1,000 refinement steps (single repetition,
    identical sequences). a: per-step cost of Inc and GUDHI recomputation
    (raw, light; 50-step centred rolling mean, dark). b: per-step cascade
    (edit plus reset survivors) and reset survivors, raw and with the same
    smoothing, and the live columns of d1, d2, d3, on one log axis;
    counts from the untimed replay (e1e2_redo --part p2counts), whose
    cascade equals the timed run's."""
    step, ms_inc, ms_g = read_csv_cols(RES / "p2_T1000_persteps.csv",
                                       ["step", "ms_mmhm_r", "ms_gudhi"])
    with open(RES / "p2_T1000_counts.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    cstep = np.array([int(r["step"]) for r in rows])
    casc = np.array([float(r["cascade"]) for r in rows])
    reset = np.array([float(r["reset_survivors"]) for r in rows])
    live = sum(np.array([int(r[k]) for r in rows])
               for k in rows[0] if k.startswith("live_dim"))
    with J.style():
        fig, (ax1, ax2) = plt.subplots(
            2, 1, figsize=(J.FULL_W, 80 * J.MM), sharex=True,
            gridspec_kw=dict(hspace=0.09, left=0.105, right=0.965,
                             top=0.965, bottom=0.12))
        dash = (0, (4.0, 1.6))
        for ms, c, light, ls, lw in (
                (ms_g, J.VERM, "#E39466", dash, 1.0),
                (ms_inc, J.BLUE, "#5D9FCE", "-", 1.3)):
            ax1.plot(step, ms, color=light, lw=0.5, zorder=1)
            if ls != "-":     # white under the dashes: gaps stay gaps
                ax1.plot(step, rolling(ms, 50), color="white",
                         lw=lw + 1.4, zorder=2)
            ax1.plot(step, rolling(ms, 50), color=c, lw=lw, ls=ls,
                     zorder=3)
        ax1.text(590, 175, "GUDHI", color=J.VERM_T, ha="left",
                 va="bottom")
        ax1.text(590, 1.25, "Inc", color=J.BLUE, ha="left", va="top")
        ax1.set_yscale("log")
        ax1.set_ylim(0.15, 600)
        ax1.set_ylabel("ms per step")
        J.panel(ax1, "a")

        ax2.plot(cstep, live, color=J.INK, lw=1.0, zorder=3)
        for y, c in ((casc, J.G_DARK), (reset, J.INK)):
            ax2.plot(cstep, y, color="#A9A9A9", lw=0.5, zorder=1)
            ax2.plot(cstep, rolling(y, 50), color=c, lw=1.3, zorder=2)
        ax2.text(590, 1.2e4, r"live columns of $\partial_1$, $\partial_2$, "
                 r"$\partial_3$", ha="left", va="top")
        ax2.text(590, 330, "cascade", ha="left", va="bottom",
                 color=J.G_DARK)
        ax2.text(590, 10, "reset survivors", ha="left", va="top")
        ax2.set_yscale("log")
        ax2.set_ylim(0.8, 2e5)
        ax2.set_yticks([1, 1e1, 1e2, 1e3, 1e4, 1e5])
        ax2.set_ylabel("columns")
        ax2.set_xlabel("refinement step")
        ax2.set_xlim(0, 1000)
        J.panel(ax2, "b")
        J.save(fig, outdir, "fig_growth")


# ------------------------------------------------------------ fig concept
def fig_concept(outdir):
    """Conceptual pipeline: three mechanism blocks (topology, row order,
    history) feed the exposure decomposition, which drives the cascade
    and the measured work. Text at >= caption size, LaTeX-rendered when
    a toolchain is present. Writes PDF (manuscript) + PNG (review)."""
    import shutil
    from matplotlib.patches import FancyBboxPatch, Polygon, Circle, \
        Rectangle, PathPatch
    from matplotlib.path import Path as MplPath

    usetex = bool(shutil.which("latex") and shutil.which("dvipng"))

    C_K, C_G, C_D = "#0072B2", "#E69F00", "#009E73"       # kappa/Gamma/Delta
    T_G = "#9C6E00"                                        # legible orange
    F_K, F_G, F_D = "#EAF2F9", "#FCF3DF", "#E7F4EF"        # light fills
    GRAY = "#444444"
    FS_TITLE, FS_BODY, FS_SMALL, FS_LABEL = 10, 9, 9, 10

    def bold(s):
        return r"\textbf{" + s + "}" if usetex else s

    with plt.rc_context({"text.usetex": usetex,
                         "text.latex.preamble":
                         r"\usepackage{amsmath}\usepackage{amssymb}"}):
        fig, ax = plt.subplots(figsize=(5.4, 3.38))
        ax.set_xlim(0, 11.2)
        ax.set_ylim(1.05, 8.05)
        ax.axis("off")

        def box(cx, cy, w, h, fc, ec, lw=1.0):
            ax.add_patch(FancyBboxPatch(
                (cx - w / 2, cy - h / 2), w, h,
                boxstyle="round,pad=0.02,rounding_size=0.18",
                fc=fc, ec=ec, lw=lw, zorder=1))

        def dotted_tag(x0, x1, xd0, xd1, y, ylab, text):
            """Reference-style dotted bracket: horizontal dotted run
            with two short drops onto the block tops, label above."""
            dot = dict(color="#888888", lw=0.9, ls=(0, (1.6, 1.6)))
            ax.plot([x0, x1], [y, y], **dot)
            ax.plot([xd0, xd0], [y, y - 0.24], **dot)
            ax.plot([xd1, xd1], [y, y - 0.24], **dot)
            ax.text(0.5 * (x0 + x1), ylab, text, ha="center",
                    va="center", fontsize=FS_SMALL, color="#666666",
                    style="italic")

        def pair_glyph(gx, gy, s=1.0, labels=True):
            """Deletion pair: pink cell D, dashed facet W, kept edges."""
            v0 = (gx - 0.44 * s, gy - 0.26 * s)
            v1 = (gx + 0.44 * s, gy - 0.26 * s)
            v2 = (gx, gy + 0.33 * s)
            ax.add_patch(Polygon([v0, v1, v2], closed=True,
                                 fc="#F3C8C0", ec="none", zorder=2))
            for a, b in ((v0, v2), (v1, v2)):
                ax.plot([a[0], b[0]], [a[1], b[1]], color="#222222",
                        lw=1.2, zorder=3)
            ax.plot([v0[0], v1[0]], [v0[1], v1[1]], color="#B14A3C",
                    lw=1.2, ls=(0, (2.5, 1.6)), zorder=3)
            if labels:
                ax.text(gx, gy + 0.02, "$D$", ha="center", va="center",
                        fontsize=FS_SMALL, color="#B14A3C", zorder=4)
                ax.text(gx, gy - 0.50 * s, "$W$", ha="center",
                        va="center", fontsize=FS_SMALL, color="#B14A3C")

        arr = dict(arrowstyle="->", color=GRAY, lw=1.1,
                   mutation_scale=13, shrinkA=1, shrinkB=1)

        # ================ pipeline row
        BH, BY = 2.00, 6.15                     # block height, centre
        B1, B2, B3, BW_ = 3.475, 6.325, 9.175, 2.35

        # input glyph (no box), like the reference's input field
        pair_glyph(1.30, 6.60, s=1.0)
        ax.text(1.30, 5.70, "edit $(D,W)$", ha="center", va="center",
                fontsize=FS_BODY)

        # block 1: exposure identity
        box(B1, BY, BW_, BH, "#F7F7F7", GRAY)
        ax.text(B1, 6.80, bold("exposure"), ha="center",
                va="center", fontsize=FS_TITLE, fontweight="bold",
                color="#222222")
        ax.text(B1, 6.40, r"$|X|=\kappa+\Gamma+\Delta$", ha="center",
                va="center", fontsize=FS_BODY)
        ax.text(B1, 6.04, r"$\le\mathrm{rank}\,M_D\le|D|$", ha="center",
                va="center", fontsize=FS_SMALL)
        bx0, bh = B1 - 0.695, 0.28
        for w, c, lab in [(0.72, C_K, r"$\kappa$"),
                          (0.28, C_G, r"$\Gamma$"),
                          (0.39, C_D, r"$\Delta$")]:
            ax.add_patch(Rectangle((bx0, 5.57), w, bh, fc=c,
                                   ec="white", lw=0.5, zorder=2))
            ax.text(bx0 + w / 2, 5.33, lab, ha="center", va="center",
                    fontsize=FS_SMALL, color=c)
            bx0 += w

        # block 2: cascade, with shared-edge strip (red/blue boundary
        # dashed, echoing the W facet)
        box(B2, BY, BW_, BH, "#F7F7F7", GRAY)
        ax.text(B2, 6.80, bold("cascade"), ha="center", va="center",
                fontsize=FS_TITLE, fontweight="bold", color="#222222")
        ax.text(B2, 6.33, r"$\mathcal{C}(D)=D\cup\mathrm{cl}(X)$",
                ha="center", va="center", fontsize=FS_BODY)
        hw, sy = 0.28, 5.82
        sx = B2 - 3 * hw
        pts = [(sx + k * hw, sy - 0.26 if k % 2 == 0 else sy + 0.26)
               for k in range(7)]
        for k in range(5):
            tri = [pts[k], pts[k + 1], pts[k + 2]]
            if k < 2:
                ax.add_patch(Polygon(tri, closed=True, fc="#F3C8C0",
                                     ec="#B14A3C", lw=0.8, zorder=2))
            else:
                ax.add_patch(Polygon(tri, closed=True, fc="none",
                                     ec=C_K, lw=0.8, hatch="////",
                                     zorder=2))
        ax.plot([pts[2][0], pts[3][0]], [pts[2][1], pts[3][1]],
                color="#B14A3C", lw=1.1, ls=(0, (2.2, 1.6)), zorder=4)
        ax.text(sx + 1.0 * hw, 5.32, "$D$", ha="center", va="center",
                fontsize=FS_SMALL, color="#B14A3C")
        ax.text(sx + 4.5 * hw, 5.32, r"$\mathrm{cl}(X)\setminus D$",
                ha="center", va="center", fontsize=FS_SMALL, color=C_K)
        ax.text(B2, 4.78, "reach: no bound in $|D|$", ha="center",
                va="center", fontsize=FS_SMALL, color="#666666",
                style="italic")

        # block 3: measured work
        box(B3, BY, BW_, BH, "#F7F7F7", GRAY)
        ax.text(B3, 6.80, bold("work"), ha="center", va="center",
                fontsize=FS_TITLE, fontweight="bold", color="#222222")
        ax.text(B3, 6.35, "additions,\ncells touched", ha="center",
                va="center", fontsize=FS_SMALL, linespacing=1.4)
        for i, h in enumerate((0.26, 0.50, 0.36, 0.68)):
            ax.add_patch(Rectangle((B3 - 0.62 + i * 0.33, 5.42), 0.26,
                                   h, fc="#999999", ec="none",
                                   zorder=2))
        ax.plot([B3 - 0.68, B3 + 0.68], [5.42, 5.42], color=GRAY,
                lw=0.7)

        # pipeline arrows
        ax.annotate("", (2.26, BY), (1.96, BY), arrowprops=arr)
        ax.annotate("", (5.11, BY), (4.69, BY), arrowprops=arr)
        ax.annotate("", (7.96, BY), (7.54, BY), arrowprops=arr)

        # dotted scope tags above the pipeline
        dotted_tag(3.00, 6.80, 3.00, 6.80, 7.42, 7.70,
                   "exact, for every valid state")
        dotted_tag(8.78, 9.58, 8.78, 9.58, 7.42, 7.70, "measured")

        # ================ bottom detail panel: the three mechanisms
        box(5.60, 2.85, 10.00, 3.10, "#FAFAFA", "#888888", lw=0.8)
        # dotted link: the mechanisms compose the exposure identity
        ax.plot([B1, B1], [4.42, 5.12],
                color="#888888", lw=0.9, ls=(0, (1.6, 1.6)))

        cols = [(2.35, C_K, "1", "topology",
                 r"$\kappa(D,W)=\mathrm{rank}\,\delta$",
                 "connecting rank of the pair"),
                (5.60, T_G, "2", "row order",
                 r"$\Gamma=r_W-P_W$",
                 "$=0$ under condition L"),
                (8.85, C_D, "3", "history",
                 r"$\Delta=(\bar r-P_s)+P_s^W$",
                 "pivot ownership")]
        for cx, c, num, name, formula, note in cols:
            ax.add_patch(Circle((cx - 1.15, 3.85), 0.17, fc="white",
                                ec=c, lw=1.1, zorder=3))
            ax.text(cx - 1.15, 3.85, num, ha="center", va="center",
                    fontsize=FS_SMALL, color=c, zorder=4)
            ax.text(cx - 0.88, 3.85, bold(name), ha="left",
                    va="center", fontsize=FS_BODY, fontweight="bold",
                    color=c)
            ax.text(cx, 3.31, formula, ha="center", va="center",
                    fontsize=FS_BODY)
            ax.text(cx, 2.89, note, ha="center", va="center",
                    fontsize=FS_SMALL, color="#666666")

        # column glyphs
        pair_glyph(2.35, 2.18, s=0.9, labels=False)
        gx, gy = 5.60, 2.18
        ax.add_patch(Rectangle((gx - 0.42, gy - 0.28), 0.84, 0.58,
                               fc="#FDFDFD", ec="#555555", lw=0.8,
                               zorder=2))
        ax.add_patch(Rectangle((gx - 0.42, gy + 0.07), 0.84, 0.23,
                               fc=C_G, alpha=0.55, ec="none", zorder=2))
        ax.text(gx + 0.58, gy + 0.185, "$W$", ha="left", va="center",
                fontsize=FS_SMALL, color=T_G)
        for yy in (gy + 0.07, gy - 0.105):
            ax.plot([gx - 0.42, gx + 0.42], [yy, yy],
                    color="#AAAAAA", lw=0.5, zorder=3)
        ax.add_patch(Rectangle((gx + 0.11, gy - 0.25), 0.15, 0.15,
                               fc=T_G, ec="#222222", lw=0.8, zorder=3))
        gx, gy = 8.85, 2.18
        ax.add_patch(Rectangle((gx - 0.55, gy - 0.28), 0.30, 0.56,
                               fc="white", ec=C_D, lw=1.1, zorder=3))
        ax.add_patch(Rectangle((gx + 0.25, gy - 0.28), 0.30, 0.56,
                               fc="none", ec=C_D, lw=1.0,
                               ls=(0, (2.2, 1.6)), alpha=0.55,
                               zorder=3))
        ax.annotate("", (gx + 0.22, gy), (gx - 0.22, gy),
                    arrowprops=dict(arrowstyle="-|>", color=C_D,
                                    lw=0.9, shrinkA=0, shrinkB=0))

        fig.subplots_adjust(left=0.005, right=0.995, top=0.995,
                            bottom=0.005)
        fig.savefig(outdir / "fig_concept.pdf")
        fig.savefig(outdir / "fig_concept.png", dpi=300)
        plt.close(fig)


# ------------------------------------------------------- fig decomposition
def _break_x(axl, axr):
    """Broken x axis between two blocks of one row: hide the facing
    spines and ticks, mark the break on the top and bottom spines."""
    axl.spines["right"].set_visible(False)
    axr.spines["left"].set_visible(False)
    axl.tick_params(which="both", right=False)
    axr.tick_params(which="both", left=False, labelleft=False)
    mk = dict(marker=[(-1, -1.8), (1, 1.8)], markersize=5, ls="none",
              color=J.INK, mec=J.INK, mew=0.6, clip_on=False, zorder=10)
    axl.plot([1, 1], [0, 1], transform=axl.transAxes, **mk)
    axr.plot([0, 0], [0, 1], transform=axr.transAxes, **mk)


def fig_decomp(outdir):
    """Per-event exposure decomposition from the audit files (actual row
    set W_act at every removal event). A removal event is one dimension
    (1 or 2) of one deletion step; events in step order. The first 12
    events are drawn wider (broken axis). a, b: kappa, Gamma, Delta per
    event under default and recency ids. c: reset survivors per event;
    events with none are omitted. Grey bands: each port's first
    deletion (its two events)."""
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    cols = ["step", "dim", "first_removal", "exposed", "kappa", "gamma",
            "delta", "reset"]
    runs = []
    for name, fname in (("default ids", "e3_audit_default.csv"),
                        ("recency ids", "e3_audit_recency.csv")):
        step, dim, first, exposed, kap, gam, dlt, reset = read_csv_cols(
            RES / fname, cols)
        o = np.lexsort((dim, step))
        kap, gam, dlt, exposed, first, reset = (
            a[o] for a in (kap, gam, dlt, exposed, first, reset))
        assert np.all(kap + gam + dlt == exposed)
        runs.append((name, kap, gam, dlt, first > 0, reset))
    n = len(runs[0][1])
    x = np.arange(n)
    cut = 12
    firsts = np.nonzero(runs[0][4])[0]
    assert np.array_equal(firsts, np.nonzero(runs[1][4])[0])
    assert firsts.max() < cut
    blocks = ((0, cut, 0.76), (cut, n, 1.0))
    # Delta: pale face, green hatch and edge (stays apart from kappa and
    # Gamma in greyscale, also in the narrow bars)
    hatch = dict(hatch="//////", hatchcolor=J.GREEN, edgecolor=J.GREEN,
                 linewidth=0.4)
    D_FACE = "#DDF2EA"
    with J.style():
        fig = plt.figure(figsize=(J.FULL_W, 100 * J.MM))
        gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1.3],
                              width_ratios=[26, 75], hspace=0.13,
                              wspace=0.04, left=0.105, right=0.975,
                              top=0.905, bottom=0.095)
        ax = np.empty((3, 2), dtype=object)
        for r in range(3):
            for c in range(2):
                kw = {}
                if r > 0:
                    kw["sharex"] = ax[0, c]
                if c > 0:
                    kw["sharey"] = ax[r, 0]
                ax[r, c] = fig.add_subplot(gs[r, c], **kw)
        for r in range(3):
            for i in firsts:
                ax[r, 0].axvspan(i - 0.5, i + 0.5, color="#E4E4E4", lw=0,
                                 zorder=0)
        for r, (name, kap, gam, dlt, _, _) in enumerate(runs):
            for c, (lo, hi, w) in enumerate(blocks):
                a, s = ax[r, c], slice(lo, hi)
                a.bar(x[s], kap[s], width=w, color=J.BLUE, lw=0)
                a.bar(x[s], gam[s], bottom=kap[s], width=w,
                      color=J.ORANGE, lw=0)
                a.bar(x[s], dlt[s], bottom=(kap + gam)[s], width=w,
                      facecolor=D_FACE, **hatch)
                plt.setp(a.get_xticklabels(), visible=False)
            ax[r, 0].set_ylim(0, 10.8)
            ax[r, 0].set_yticks([0, 5, 10])
            ax[r, 0].set_ylabel(r"$|X|$")
            tot = (int(kap.sum()), int(gam.sum()), int(dlt.sum()))
            ax[r, 1].text(0.97, 0.93, name + r":\ \ $\sum\kappa=%d$, "
                          r"$\sum\Gamma=%d$, $\sum\Delta=%d$" % tot,
                          transform=ax[r, 1].transAxes, ha="right",
                          va="top")
            J.panel(ax[r, 0], "ab"[r])
        handles = [Patch(fc=J.BLUE, lw=0, label=r"$\kappa$, topology"),
                   Patch(fc=J.ORANGE, lw=0, label=r"$\Gamma$, row order"),
                   Patch(facecolor=D_FACE, label=r"$\Delta$, history",
                         **hatch)]
        fig.legend(handles=handles, loc="lower center", ncol=3,
                   bbox_to_anchor=(0.54, 0.915), borderaxespad=0,
                   handlelength=1.3, handleheight=0.9,
                   columnspacing=1.8, handletextpad=0.5)

        (_, _, _, _, _, rd), (_, _, _, _, _, rr) = runs
        for c, (lo, hi, _) in enumerate(blocks):
            a, s = ax[2, c], slice(lo, hi)
            m = rd[s] > 0
            a.plot(x[s][m], rd[s][m], ls="none", marker="o", ms=3.4,
                   mfc="none", mec=J.INK, mew=0.6, zorder=2)
            m = rr[s] > 0
            a.plot(x[s][m], rr[s][m], ls="none", marker="o", ms=2.2,
                   mfc=J.INK, mec=J.INK, mew=0, zorder=3)
        ax[2, 0].set_yscale("log")
        ax[2, 0].set_ylim(0.6, 2000)
        ax[2, 0].set_yticks([1, 10, 100, 1000])
        ax[2, 0].set_ylabel(r"$|\mathcal{C}(D)\setminus D|$")
        J.panel(ax[2, 0], "c")
        h = [Line2D([], [], ls="none", marker="o", ms=3.4, mfc="none",
                    mec=J.INK, mew=0.6, label="default ids"),
             Line2D([], [], ls="none", marker="o", ms=2.2, mfc=J.INK,
                    mec=J.INK, mew=0, label="recency ids")]
        ax[2, 1].legend(handles=h, loc="upper right", ncol=2,
                        handletextpad=0.2, columnspacing=1.2,
                        borderaxespad=0.3)
        ax[0, 0].set_xlim(-0.7, cut - 0.3)
        ax[0, 0].set_xticks([0, 4, 8])
        ax[0, 1].set_xlim(cut - 1.0, n + 2.5)
        ax[0, 1].set_xticks([50, 100, 150, 200])
        for r in range(3):
            _break_x(ax[r, 0], ax[r, 1])
        fig.align_ylabels(ax[:, 0])
        p0, p1 = ax[2, 0].get_position(), ax[2, 1].get_position()
        fig.text(0.5 * (p0.x0 + p1.x1), p0.y0 - 0.047, "removal event",
                 ha="center", va="top")
        J.save(fig, outdir, "fig_decomp")


# ------------------------------------------------------- fig double gyre
def _hole_centres(coords, sp, thr):
    """Centres of the holes of the full subcomplex on {sp <= thr}: the
    components of the remaining vertices, adjacent along the edges of
    the triangulation (horizontal, vertical, the '/' diagonal), that do
    not reach the border of the domain."""
    xs = sorted({x for x, _ in coords.values()})
    ys = sorted({y for _, y in coords.values()})
    ix = {x: i for i, x in enumerate(xs)}
    iy = {y: j for j, y in enumerate(ys)}
    out = {(ix[x], iy[y]): (x, y) for v, (x, y) in coords.items()
           if sp[v] > thr}
    seen, holes = set(), []
    nbr = ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1))
    for start in sorted(out):
        if start in seen:
            continue
        comp, stack, border = [], [start], False
        seen.add(start)
        while stack:
            i, j = stack.pop()
            comp.append(out[(i, j)])
            if i in (0, len(xs) - 1) or j in (0, len(ys) - 1):
                border = True
            for di, dj in nbr:
                q = (i + di, j + dj)
                if q in out and q not in seen:
                    seen.add(q)
                    stack.append(q)
        if not border:
            holes.append(tuple(np.mean(np.array(comp), axis=0)))
    return holes


def _components(S, E):
    """Component label of every vertex of the graph (S, E)."""
    par = {v: v for v in S}

    def find(a):
        while par[a] != a:
            par[a] = par[par[a]]
            a = par[a]
        return a
    for a, b in E:
        ra, rb = find(a), find(b)
        if ra != rb:
            par[ra] = rb
    return {v: find(v) for v in S}


def _merge_sites(coords, early, late):
    """Where components of the earlier complex are joined in the later
    one: for each later component holding several earlier ones, the
    midpoint of a shortest path in the later complex from the earlier
    components already joined to the next one. early, late = (S, E)."""
    from collections import deque, defaultdict
    (S0, E0), (S1, E1) = early, late
    l0, l1 = _components(S0, E0), _components(S1, E1)
    adj = defaultdict(list)
    for a, b in E1:
        adj[a].append(b)
        adj[b].append(a)
    groups = defaultdict(set)
    for v in S1:
        if v in l0:
            groups[l1[v]].add(l0[v])
    sites = []
    for c1 in sorted(groups):
        olds = groups[c1]
        joined = {min(olds)}
        while joined != olds:
            src = sorted(v for v in S1
                         if l1[v] == c1 and l0.get(v) in joined)
            prev = {v: None for v in src}
            dq, hit = deque(src), None
            while dq:
                u = dq.popleft()
                if l0.get(u) is not None and l0[u] not in joined:
                    hit = u
                    break
                for w in adj[u]:
                    if w not in prev:
                        prev[w] = u
                        dq.append(w)
            path, h = [], hit
            while h is not None:
                path.append(coords[h])
                h = prev[h]
            sites.append(tuple(np.mean(np.array(path), axis=0)))
            joined.add(l0[hit])
    return sites


def fig_doublegyre(outdir):
    """Application workload. a, b: the three sublevel complexes of the
    double-gyre speed at two event times, drawn simplex by simplex
    (triangles filled, edges in no triangle as segments), nested (thin
    inside split inside loop); a hole circled in a, the two merges since
    t = 3.45 circled in b. The drawn complexes are checked against the
    Betti numbers of the run. c: Betti numbers that change (split beta0;
    split and loop beta1). d: per step, the edit (columns inserted or
    deleted, dimensions >= 1) and Inc's reset survivors, one row per
    regime, from the E6 replay of the same streams (its cascade equals the
    application run's at every step, asserted). e: per-step cost of Inc
    and GUDHI recomputation. Grey spans mark steps that leave the complex
    unchanged."""
    from matplotlib.collections import PolyCollection, LineCollection
    from matplotlib.patches import Patch, Circle
    from matplotlib.transforms import blended_transform_factory as blend
    from experiments.e4_application import (speed, build_triangulation,
                                            A)
    U = np.pi * A
    regimes = [("thin", 0.35), ("split", 0.70), ("loop", 1.10)]
    data = {tag: read_csv_cols(RES / f"e4_app_{tag}.csv",
                               ["t", "b0", "b1", "ms_inc", "ms_gudhi",
                                "edit_cells"])
            for tag, _ in regimes}
    betti = {tag: {round(t, 2): (int(b0), int(b1))
                   for t, b0, b1 in zip(*data[tag][:3])}
             for tag, _ in regimes}
    coords, simps = build_triangulation(96, 48)
    verts = [s[0] for s in simps if len(s) == 1]
    edges = [s for s in simps if len(s) == 2]
    tris = [s for s in simps if len(s) == 3]
    fills = {"loop": "#CFCFCF", "split": "#9E9E9E", "thin": "#4A4A4A"}
    lines = {"loop": "#A6A6A6", "split": "#6E6E6E", "thin": "#2E2E2E"}
    snaps = [1.75, 3.65]
    t_before = 3.45            # last time before b with split beta0 = 6

    def complex_at(sp, thr):
        S = {v for v in verts if sp[v] <= thr}
        E = [e for e in edges if e[0] in S and e[1] in S]
        F = [f for f in tris if f[0] in S and f[1] in S and f[2] in S]
        return S, E, F

    with J.style():
        fig = plt.figure(figsize=(J.FULL_W, 178 * J.MM))
        outer = fig.add_gridspec(2, 1, height_ratios=[0.33, 1.5],
                                 hspace=0.13, left=0.115, right=0.955,
                                 top=0.932, bottom=0.045)
        top = outer[0].subgridspec(1, 2, wspace=0.13)
        # rows: beta0, beta1 | spacer | three workload rows | spacer |
        # three cost rows
        low = outer[1].subgridspec(
            10, 1, height_ratios=[1.0, 0.55, 0.22, 0.8, 0.8, 0.8, 0.22,
                                  1, 1, 1], hspace=0.1)
        circ = dict(fc="none", ec=J.INK, lw=0.7, zorder=3)
        map_axes = []
        for col, t in enumerate(snaps):
            ax = fig.add_subplot(top[0, col])
            map_axes.append(ax)
            sp = {v: speed(*coords[v], t) for v in verts}
            for tag, cf in (("loop", 1.10), ("split", 0.70),
                            ("thin", 0.35)):
                S, E, F = complex_at(sp, cf * U)
                lab = _components(S, E)
                b0 = len(set(lab.values()))
                b1 = b0 - (len(S) - len(E) + len(F))
                assert (b0, b1) == betti[tag][round(t, 2)], (tag, t)
                pc = PolyCollection([[coords[v] for v in f] for f in F],
                                    facecolor=fills[tag],
                                    edgecolor=fills[tag], linewidth=0.2,
                                    zorder=-5)
                pc.set_rasterized(True)
                ax.add_collection(pc)
                in_f = set()
                for a, b, c in F:
                    in_f.update(((a, b), (a, c), (b, c)))
                free = [[coords[a], coords[b]] for a, b in E
                        if (a, b) not in in_f]
                if free:
                    ax.add_collection(LineCollection(
                        free, colors=lines[tag], linewidths=1.2,
                        capstyle="round", zorder=-4))
                lone = S - {v for e in E for v in e}
                if lone:
                    ax.plot(*zip(*(coords[v] for v in lone)), ls="none",
                            marker="o", ms=1.6, color=lines[tag],
                            zorder=-4)
            holes = _hole_centres(coords, sp, 1.10 * U)
            assert len(holes) == betti["loop"][round(t, 2)][1]
            for hx, hy in holes:
                ax.add_patch(Circle((hx, hy), 0.07, **circ))
            if col == 1:
                sp0 = {v: speed(*coords[v], t_before) for v in verts}
                S0, E0, _ = complex_at(sp0, 0.70 * U)
                S1, E1, _ = complex_at(sp, 0.70 * U)
                assert betti["split"][t_before][0] == 6
                sites = _merge_sites(coords, (S0, E0), (S1, E1))
                assert len(sites) == 6 - betti["split"][round(t, 2)][0]
                for mx, my in sites:
                    ax.add_patch(Circle((mx, my), 0.07, **circ))
            ax.set_aspect("equal")
            ax.set_xlim(0, 2)
            ax.set_ylim(0, 1)
            ax.set_xticks([0, 1, 2])
            ax.set_yticks([0, 1])
            ax.set_xlabel(r"$x$", labelpad=1)
            if col == 0:
                ax.set_ylabel(r"$y$")
            else:
                ax.set_yticklabels([])
            # letters on the row of the time labels: a in the letter
            # column of c and d, b at the left edge of its own map
            ax.apply_aspect()
            pos = ax.get_position()
            w_mm = fig.get_size_inches()[0] * 25.4
            yl = pos.y1 + 0.03 * pos.height
            xa = pos.x0 - 9.0 / w_mm if col == 0 else pos.x0
            fig.text(xa, yl, J.bold("ab"[col]), ha="left", va="bottom",
                     fontsize=J.FS + 0.5, fontweight="bold")
            dx = 0.0 if col == 0 else 3.2 / w_mm
            fig.text(pos.x0 + dx, yl, r"$t=%.2f$" % t, ha="left",
                     va="bottom")
        handles = [Patch(fc=fills[tag], ec=J.INK, lw=0.4, label=lab)
                   for tag, lab in (
                       ("thin", r"thin, $c=0.35\,\pi A$"),
                       ("split", r"split, $0.70\,\pi A$"),
                       ("loop", r"loop, $1.10\,\pi A$"))]
        fig.legend(handles=handles, loc="lower center", ncol=3,
                   bbox_to_anchor=(0.535, 0.962), borderaxespad=0,
                   handlelength=1.1, handleheight=0.85,
                   columnspacing=1.8, handletextpad=0.5)

        ax0 = fig.add_subplot(low[0])
        t, b0, _, _, _, _ = data["split"]
        ax0.step(t, b0, where="post", color=J.INK, lw=1.0)
        ax0.set_yticks([4, 6, 8])
        ax0.set_ylim(3.3, 8.9)
        ax0.set_ylabel(r"$\beta_0$")
        ax0.text(8.8, 4.2, "split", ha="left", va="bottom")
        ax1 = fig.add_subplot(low[1], sharex=ax0)
        t, _, b1, _, _, _ = data["loop"]
        ax1.step(t, b1, where="post", color="#ABABAB", lw=2.2)
        ax1.text(2.5, 0.47, "loop", ha="center", va="center",
                 color=J.GREY_T)
        t, _, b1, _, _, _ = data["split"]
        ax1.step(t, b1, where="post", color=J.INK, lw=0.8)
        ax1.text(4.12, 0.62, "split", ha="left", va="center")
        ax1.set_yticks([0, 1])
        ax1.set_ylim(-0.35, 1.6)
        ax1.set_ylabel(r"$\beta_1$")
        J.panel(ax0, "c")

        def spans_of(t, ecells):
            dt = float(np.median(np.diff(t)))
            out = []
            for te in t[ecells == 0]:
                if out and te - dt / 2 <= out[-1][1] + 1e-9:
                    out[-1][1] = te + dt / 2
                else:
                    out.append([te - dt / 2, te + dt / 2])
            return out

        work_axes = []
        for k, (tag, _) in enumerate(regimes):
            ax = fig.add_subplot(low[k + 3], sharex=ax0)
            t, _, _, _, _, ecells = data[tag]
            with open(RES / f"e6_persteps_gyre_{tag}_default_r5.csv",
                      newline="") as f:
                rr = list(csv.DictReader(f))
            with open(RES / f"e4_app_{tag}.csv", newline="") as f:
                casc = [int(r["cascade"]) for r in csv.DictReader(f)]
            assert [int(r["trace_cascade"]) for r in rr] == casc
            reset = np.array([int(r["trace_reset"]) for r in rr], float)
            edit = np.array([int(r["trace_cascade"]) for r in rr],
                            float) - reset
            for lo_, hi_ in spans_of(t, ecells):
                ax.axvspan(lo_, hi_, color="#DCDCDC", lw=0, zorder=-1)
            ax.step(t, np.where(edit > 0, edit, np.nan), where="mid",
                    color=J.G_MID, lw=0.7)
            nz = reset > 0
            ax.vlines(t[nz], 0.5, reset[nz], color=J.INK, lw=0.6)
            ax.plot(t[nz], reset[nz], ls="none", marker="o", ms=1.6,
                    color=J.INK)
            ax.set_yscale("log")
            ax.set_ylim(0.6, 2500)
            ax.set_yticks([1, 30, 1000])
            ax.set_yticklabels([r"$1$", r"$30$", r"$10^3$"])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.text(1.015, 0.5, tag, transform=ax.transAxes, ha="left",
                    va="center", rotation=270)
            work_axes.append(ax)
        lab_bg = dict(fc="white", ec="none", pad=0.5)
        work_axes[0].text(0.12, 900, "edit", color=J.G_DARK, ha="left",
                          va="top", bbox=lab_bg, zorder=6)
        work_axes[0].text(2.1, 900, "reset survivors", color=J.INK,
                          ha="left", va="top", bbox=lab_bg, zorder=6)
        J.panel(work_axes[0], "d")
        cost_axes = []
        for k, (tag, _) in enumerate(regimes):
            ax = fig.add_subplot(low[k + 7], sharex=ax0)
            t, _, _, ms_inc, ms_g, ecells = data[tag]
            ax.plot(t, ms_g, color=J.VERM, lw=0.8, ls=(0, (3.0, 1.4)))
            ax.plot(t, ms_inc, color=J.BLUE, lw=0.7)
            # grey spans: steps that leave the complex unchanged
            for lo_, hi_ in spans_of(t, ecells):
                ax.axvspan(lo_, hi_, color="#DCDCDC", lw=0, zorder=-1)
            ax.set_yscale("log")
            ax.set_ylim(0.007, 300)
            ax.set_yticks([1e-2, 1, 1e2])
            ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
            ax.text(1.015, 0.5, tag, transform=ax.transAxes, ha="left",
                    va="center", rotation=270)
            cost_axes.append(ax)
        cost_axes[0].text(0.12, 9.0, "GUDHI", color=J.VERM_T, ha="left",
                          va="bottom")
        cost_axes[0].text(0.12, 0.33, "Inc", color=J.BLUE, ha="left",
                          va="top")
        J.panel(cost_axes[0], "e")
        for ax in [ax0, ax1] + work_axes + cost_axes[:-1]:
            plt.setp(ax.get_xticklabels(), visible=False)
        cost_axes[-1].set_xlabel(r"$t$")
        cost_axes[-1].set_xlim(0, 10)
        for t in snaps:
            for ax in [ax0, ax1] + work_axes + cost_axes:
                ax.axvline(t, color=J.G_DARK, lw=0.6, ls=(0, (1.0, 1.6)),
                           zorder=0)
        xl = 0.028
        for ax in (map_axes[0], ax0, ax1):
            ax.yaxis.set_label_coords(xl, 0.5,
                                      transform=blend(fig.transFigure,
                                                      ax.transAxes))
        y0 = cost_axes[-1].get_position().y0
        y1 = cost_axes[0].get_position().y1
        fig.text(xl, 0.5 * (y0 + y1), "ms per step", rotation=90,
                 ha="right", va="center")
        y0 = work_axes[-1].get_position().y0
        y1 = work_axes[0].get_position().y1
        fig.text(xl, 0.5 * (y0 + y1), "columns per step", rotation=90,
                 ha="right", va="center")
        J.save(fig, outdir, "fig_doublegyre")


def fig_geometry(outdir):
    """A membrane deletion in the boundary matrix of dimension 2 (columns
    triangles, rows edges), drawn as a simplicial complex in the colours
    of Figure 1: deleted triangles D (pink), the exposed one x (darker),
    the removed rows W_act (dashed, as W in Figure 1) and the kept
    admissible row e (dotted), the rim rows (thick). Squares mark the
    pivots of the six deleted columns: five lie in W_act, low(x) (white)
    on the rim. The reset survivors (hatched) are reached from x through
    stored uses (arrows). The ring around the membrane is a genuine
    triangulation."""
    from matplotlib.patches import Polygon as Poly, FancyArrowPatch
    D_FILL, X_FILL, W_COL = "#F3C8C0", "#E0907E", "#B14A3C"
    with J.style():
        fig = plt.figure(figsize=(80 * J.MM, 62.7 * J.MM))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_aspect("equal")
        ax.axis("off")
        c0 = (0.0, 0.0)
        hexp = [(np.cos(a), np.sin(a))
                for a in np.linspace(0, 2 * np.pi, 7)[:6]]
        outer = [(1.9 * np.cos(a), 1.9 * np.sin(a))
                 for a in np.linspace(0, 2 * np.pi, 13)[:12]]
        ring = []
        for i in range(6):
            p, q = hexp[i], hexp[(i + 1) % 6]
            o0, o1, o2 = outer[2 * i], outer[2 * i + 1], \
                outer[(2 * i + 2) % 12]
            ring += [(p, o0, o1), (p, o1, q), (q, o1, o2)]
        for i in range(6):
            ax.add_patch(Poly([c0, hexp[i], hexp[(i + 1) % 6]],
                              closed=True, ec="none", zorder=1,
                              fc=X_FILL if i == 5 else D_FILL))
        for k in (16, 17):
            ax.add_patch(Poly(ring[k], closed=True, fc="white",
                              ec=J.BLUE, lw=0, hatch="/////", zorder=1))
        rim = {tuple(sorted((hexp[i], hexp[(i + 1) % 6])))
               for i in range(6)}
        edges = set()
        for tri in ring:
            for a, b in ((0, 1), (1, 2), (2, 0)):
                edges.add(tuple(sorted((tri[a], tri[b]))))
        for e in sorted(edges - rim):
            ax.plot(*zip(*e), color=J.INK, lw=0.5, zorder=2)
        for k in (16, 17):
            xs, ys = zip(*(list(ring[k]) + [ring[k][0]]))
            ax.plot(xs, ys, color=J.BLUE, lw=0.6, zorder=3)
        for i, p in enumerate(hexp):
            if i == 2:
                ax.plot([0, p[0]], [0, p[1]], color=W_COL, lw=1.4,
                        ls=(0, (0.05, 1.9)), dash_capstyle="round",
                        zorder=4)
            else:
                ax.plot([0, p[0]], [0, p[1]], color=W_COL, lw=1.4,
                        ls=(0, (2.4, 1.6)), dash_capstyle="butt",
                        zorder=4)
        for e in sorted(rim):
            ax.plot(*zip(*e), color=J.INK, lw=1.6, zorder=4,
                    solid_capstyle="round")
        V = [c0] + hexp + outer
        ax.plot(*zip(*V), ls="none", marker="o", ms=2.0, color=J.INK,
                zorder=5)
        for i, p in enumerate(hexp):
            if i != 2:
                ax.plot(0.42 * p[0], 0.42 * p[1], ls="none", marker="s",
                        ms=3.4, mfc=J.INK, mec=J.INK, mew=0, zorder=6)
        lx = (0.5 + 0.35 * 0.5, -0.866 + 0.35 * 0.866)
        ax.plot(*lx, ls="none", marker="s", ms=4.0, mfc="white",
                mec=J.INK, mew=0.8, zorder=6)
        from matplotlib import patheffects as pe
        arr = dict(arrowstyle="-|>", mutation_scale=7.5, lw=0.9,
                   color=J.INK, shrinkA=0, shrinkB=0, zorder=7,
                   connectionstyle="arc3,rad=-0.35",
                   path_effects=[pe.withStroke(linewidth=2.6,
                                               foreground="white")])
        ax.add_patch(FancyArrowPatch((0.6, -0.32), (1.02, -0.5), **arr))
        ax.add_patch(FancyArrowPatch((1.15, -0.5), (1.5, -0.3), **arr))
        ax.text(-0.5, -0.29, "$D$", ha="center", va="center", zorder=6)
        ax.text(0.42, -0.24, "$x$", ha="center", va="center", zorder=6)
        # edge labels sit on their edges (pink box), region labels inside
        on_edge = dict(ha="center", va="center", zorder=6,
                       bbox=dict(boxstyle="square,pad=0.12", fc=D_FILL,
                                 ec="none"))
        p1, p2 = hexp[1], hexp[2]
        ax.text(0.62 * p1[0], 0.62 * p1[1], r"$W_{\mathrm{act}}$",
                **on_edge)
        ax.text(0.62 * p2[0], 0.62 * p2[1], "$e$", **on_edge)
        ax.annotate(r"$\mathrm{low}(x)$", xy=lx, xytext=(1.02, -1.1),
                    ha="center", va="center", zorder=7,
                    bbox=dict(fc="white", ec="none", pad=0.6),
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=J.INK,
                                    shrinkA=1.5, shrinkB=2))
        ax.annotate(r"$\mathcal{C}(D)\setminus D$", xy=(1.74, -0.36),
                    xytext=(2.03, 0.12), ha="left", va="bottom",
                    color=J.BLUE, zorder=7,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=J.BLUE,
                                    shrinkA=1, shrinkB=0))
        ax.set_xlim(-2.0, 3.1)
        ax.set_ylim(-2.0, 2.0)
        J.save(fig, outdir, "fig_geometry")


# ------------------------------------------------------------ fig E2
def fig_locality(outdir):
    """Cost against the edit size at a fixed complex (|F| = 1,280).
    a: reset survivors at the 200 editing steps of each membrane size s;
    steps without any are omitted and counted on top (the median is 0 at
    every s); triangles mark steps 0 to 10. b: mean cost per step (all
    263 steps) against the edit size, log-log, with the least-squares
    line through the five sizes. The sizes are a deterministic sweep of
    one run, so the slope describes the sweep; no interval is given.
    Returns the slope."""
    s_vals, edit, ms = read_csv_cols(RES / "e2_locality.csv",
                                     ["s_nominal", "edit_median",
                                      "ms_mean"])
    with open(RES / "e2_locality_persteps.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    from matplotlib.transforms import blended_transform_factory as blend
    with J.style():
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(J.FULL_W, 52 * J.MM),
            gridspec_kw=dict(wspace=0.3, left=0.1, right=0.975,
                             bottom=0.17, top=0.9, width_ratios=[1.25, 1]))
        for k, s in enumerate(s_vals.astype(int)):
            sel = [r for r in rows if int(r["s_nominal"]) == s
                   and int(r["edit_columns"]) > 0]
            st = np.array([int(r["step"]) for r in sel])
            x = np.array([int(r["reset_survivors"]) for r in sel])
            assert len(x) == 200
            nz = x > 0
            v, early = x[nz], st[nz] <= 10
            # beeswarm: equal values side by side, early steps first
            xs = np.full(len(v), float(k))
            for val in np.unique(v):
                idx = np.nonzero(v == val)[0]
                idx = idx[np.argsort(~early[idx], kind="stable")]
                m = len(idx)
                dx = min(0.09, 0.66 / max(m - 1, 1))
                xs[idx] = k + (np.arange(m) - (m - 1) / 2) * dx
            ax1.plot(xs[~early], v[~early], ls="none", marker="o",
                     ms=2.1, mfc="white", mec=J.G_DARK, mew=0.5, zorder=2)
            ax1.plot(xs[early], v[early], ls="none", marker="^", ms=3.2,
                     mfc="white", mec=J.INK, mew=0.6, zorder=3)
            ax1.text(k, 1.03, r"$%d$" % int((x == 0).sum()), ha="center",
                     va="bottom", color=J.G_DARK,
                     transform=blend(ax1.transData, ax1.transAxes))
        ax1.set_yscale("log")
        ax1.set_ylim(0.7, 600)
        ax1.set_yticks([1, 10, 100, 1000])
        ax1.set_xlim(-0.6, len(s_vals) - 0.4)
        ax1.set_xticks(range(len(s_vals)))
        ax1.set_xticklabels([str(int(s)) for s in s_vals])
        ax1.tick_params(axis="x", which="both", top=False, bottom=False)
        ax1.set_xlabel(r"membrane size $s$")
        ax1.set_ylabel(r"$|\mathcal{C}(D)\setminus D|$ per step")
        J.panel(ax1, "a")

        X, Y = np.log10(edit), np.log10(ms)
        slope, icpt = np.polyfit(X, Y, 1)
        xx = np.array([edit.min() / 1.3, edit.max() * 1.3])
        ax2.plot(xx, 10 ** icpt * xx ** slope, color=J.G_MID, lw=0.7,
                 zorder=1)
        ax2.plot(edit, ms, ls="none", marker="o", ms=4.0, mfc="none",
                 mec=J.BLUE, mew=1.0, zorder=3)
        for e_, m_, s_ in zip(edit, ms, s_vals):
            first = s_ == s_vals[0]
            ax2.annotate(r"$s=%d$" % int(s_), (e_, m_),
                         xytext=(0, 4) if first else (-3.5, 3),
                         textcoords="offset points",
                         ha="center" if first else "right",
                         va="bottom")
        ax2.text(0.95, 0.05, "slope $%.2f$" % slope,
                 transform=ax2.transAxes, ha="right", va="bottom")
        ax2.set_xscale("log")
        ax2.set_yscale("log")
        ax2.set_xlim(6, 300)
        ax2.set_ylim(0.15, 2.4)
        ax2.set_xticks(edit)
        ax2.set_xticklabels([str(int(e)) for e in edit])
        ax2.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax2.set_yticks([0.2, 0.5, 1, 2])
        ax2.set_yticklabels(["0.2", "0.5", "1", "2"])
        ax2.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax2.set_xlabel("edit size, columns")
        ax2.set_ylabel("ms per step")
        J.panel(ax2, "b")
        J.save(fig, outdir, "fig_locality")
        return slope


# ------------------------------------------------------------ fig 3
def fig_prediction(outdir, p3csv):
    step, edit, cdef, crec, first = read_csv_cols(
        p3csv, ["step", "edit", "cascade_default", "cascade_recency",
                "first_removal"])
    keep = edit > 0                       # omit no-op steps (edit 0)
    step, edit, cdef, crec, first = (a[keep] for a in
                                     (step, edit, cdef, crec, first))
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    ax.plot(step, edit, color="#000000", lw=0.7, zorder=1)
    ax.scatter(step, cdef, s=9, facecolors="none", edgecolors=C_INC,
               lw=0.7, zorder=3)
    ax.scatter(step, crec, s=5, color=C_RECENCY, marker="x", lw=0.7,
               zorder=4)
    for i in np.flatnonzero(first > 0):
        ax.annotate("", (step[i], cdef[i] * 1.1),
                    xytext=(step[i], cdef[i] * 1.9),
                    arrowprops=dict(arrowstyle="-|>", color="#000000",
                                    lw=0.7))
    ax.annotate("first deletion of each port (init-era row ids)",
                (16, 780), fontsize=8, ha="left")
    ax.annotate("default rows", (150, 170), color=C_INC, fontsize=9)
    ax.annotate("recency rows", (150, 60.5), color=C_RECENCY, fontsize=9)
    ax.annotate("edit size", (16, 47.2), color="#000000", fontsize=8,
                va="top")
    ax.set_yscale("log")
    ax.set_ylim(45, 1100)
    ax.set_xlabel(r"step (Ports-$S^2$, three ports; no-op steps omitted)")
    ax.set_ylabel("cascade, columns")
    ax.set_xlim(-4, 267)
    ax.tick_params(which="minor", length=0)
    fig.tight_layout()
    fig.savefig(outdir / "fig_prediction.pdf")
    plt.close(fig)


# ------------------------------------------------- representations (r5)
REPR_ENGINES = [  # key, label, colour, marker, filled
    ("trace", "trace, id (Inc)", J.BLUE, "o", True),
    ("trace_pivot", "trace, pivot", J.BLUE, "o", False),
    ("vclosure", "closure rule", J.G_DARK, "s", True),
    ("vreset", "algebraic", J.VERM, "^", True),
    ("sirup", "SiRUP", J.GREEN, "D", True),
]
REPR_STREAMS = [("p3", "Ports"), ("gyre_thin", "thin"),
                ("gyre_split", "split"), ("gyre_loop", "loop"),
                ("p2", "Growth")]


def _mk(ax, x, y, eng, **kw):
    _, _, c, m, filled = eng
    ax.plot(x, y, ls="none", marker=m, ms=3.6, mew=0.8, color=c,
            mfc=c if filled else "white", zorder=3, **kw)


def fig_repr(outdir, order="default"):
    """Five dependency representations on identical streams (protocol
    r5): survivors rebuilt, cells touched in R and V, peak heap, and
    the paired step-time ratio to Inc with its 95.9% interval."""
    rows = list(csv.DictReader(open(RES / "e6_stats_r5.csv")))
    rat = list(csv.DictReader(open(RES / "e6_ratios_r5.csv")))
    get = {(r["workload"], r["engine"]): r for r in rows
           if r["row_order"] == order}
    rget = {(r["workload"], r["num"]): r for r in rat
            if r["row_order"] == order and r["den"] == "trace"}
    off = np.linspace(-0.28, 0.28, len(REPR_ENGINES))
    with J.style():
        fig, axs = plt.subplots(2, 2, figsize=(J.FULL_W, 92 * J.MM))
        fig.subplots_adjust(left=0.1, right=0.99, top=0.86, bottom=0.075,
                            hspace=0.32, wspace=0.3)
        specs = [(axs[0, 0], "rebuilt", 1, "survivors rebuilt"),
                 (axs[0, 1], "work_cells", 1, "cells touched"),
                 (axs[1, 0], "peak_MB", 1, "peak heap (MB)")]
        for ax, key, scale, lab in specs:
            for k, eng in enumerate(REPR_ENGINES):
                for i, (w, _) in enumerate(REPR_STREAMS):
                    _mk(ax, i + off[k], float(get[w, eng[0]][key]) * scale, eng)
            ax.set_yscale("log")
            ax.set_ylabel(lab)
        ax = axs[1, 1]
        ax.axhline(1.0, color=J.G_MID, lw=0.6, zorder=1)
        for k, eng in enumerate(REPR_ENGINES[1:], start=1):
            for i, (w, _) in enumerate(REPR_STREAMS):
                r = rget[w, eng[0]]
                m, lo, hi = float(r["median"]), float(r["ci_lo"]), float(r["ci_hi"])
                ax.plot([i + off[k]] * 2, [lo, hi], color=eng[2], lw=0.8,
                        zorder=2)
                _mk(ax, i + off[k], m, eng)
        ax.set_yscale("log")
        ax.set_ylabel("step time / Inc")
        ax.yaxis.set_major_locator(matplotlib.ticker.FixedLocator(
            [0.5, 1, 2, 5, 10, 20]))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(
            ["0.5", "1", "2", "5", "10", "20"]))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        for ax, letter in zip(axs.flat, "abcd"):
            ax.set_xticks(range(len(REPR_STREAMS)))
            ax.set_xticklabels([lab for _, lab in REPR_STREAMS])
            ax.set_xlim(-0.5, len(REPR_STREAMS) - 0.5)
            ax.tick_params(axis="x", which="minor", bottom=False, top=False)
            J.panel(ax, letter)
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls="none", marker=e[3], ms=3.8, mew=0.8,
                     color=e[2], mfc=e[2] if e[4] else "white")
              for e in REPR_ENGINES]
        fig.legend(hs, [e[1] for e in REPR_ENGINES], loc="upper center",
                   ncol=3, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3,
                   columnspacing=1.4, handlelength=1.0)
        J.save(fig, outdir, "fig_repr")


def fig_starpath(outdir):
    """Exact storage of the two simple families before one deletion: the
    star with decreasing leaf ids and the path. Markers: measured
    dependency entries (uses for the trace rules, nonzeros of V for the
    others); lines: the counts n(n-1)/2, 2n-1, n-1 and n(n+1)/2."""
    rows = list(csv.DictReader(open(RES / "e6_synth_stats_r5.csv")))
    dep = {(r["family"], int(r["n"]), r["engine"]): int(r["dep_before"])
           for r in rows}
    ns = sorted({int(r["n"]) for r in rows})
    nn = np.geomspace(ns[0] * 0.75, ns[-1] * 1.3, 60)
    quad_lo = lambda n: n * (n - 1) / 2
    quad_hi = lambda n: n * (n + 1) / 2
    lin_a = lambda n: 2 * n - 1
    lin_b = lambda n: n - 1
    # (trace count, label), (V count, label)
    form = {"star": ((quad_lo, r"$n(n-1)/2$"), (lin_a, r"$2n-1$")),
            "path": ((lin_b, r"$n-1$"), (quad_hi, r"$n(n+1)/2$"))}
    with J.style():
        fig, axs = plt.subplots(1, 2, figsize=(J.FULL_W, 54 * J.MM),
                                sharey=True)
        fig.subplots_adjust(left=0.105, right=0.985, top=0.80, bottom=0.2,
                            wspace=0.2)
        for ax, fam, letter in zip(axs, ("star", "path"), "ab"):
            (ft, lt), (fv, lv) = form[fam]
            ax.plot(nn, ft(nn), color=J.BLUE, lw=0.8, zorder=1)
            ax.plot(nn, fv(nn), color=J.G_DARK, lw=0.8, ls=(0, (3, 2)),
                    zorder=1)
            from matplotlib.lines import Line2D
            fl = [Line2D([], [], color=J.BLUE, lw=0.8),
                  Line2D([], [], color=J.G_DARK, lw=0.8, ls=(0, (3, 2)))]
            if fam == "star":
                ax.legend(fl, [lt, lv], loc="lower right", frameon=False,
                          handlelength=1.8, borderaxespad=0.3,
                          labelspacing=0.25)
            else:
                ax.legend(fl, [lt, lv], loc="upper left", frameon=False,
                          bbox_to_anchor=(0.0, 0.87), handlelength=1.8,
                          borderaxespad=0.3, labelspacing=0.25)
            for k, eng in enumerate(REPR_ENGINES):
                for n in ns:
                    _mk(ax, n * (1.0 + 0.07 * (k - 2)), dep[fam, n, eng[0]],
                        eng)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlim(nn[0], nn[-1])
            ax.set_ylim(40, 2.5e7)
            ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator(ns))
            ax.xaxis.set_major_formatter(matplotlib.ticker.FixedFormatter(
                [f"{n:,}" for n in ns]))
            ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
            ax.set_xlabel("$n$")
            ax.text(0.04, 0.95, "star" if fam == "star" else "path",
                    transform=ax.transAxes, va="top", ha="left")
            J.panel(ax, letter)
        axs[0].set_ylabel("dependency entries")
        from matplotlib.lines import Line2D
        hs = [Line2D([], [], ls="none", marker=e[3], ms=3.8, mew=0.8,
                     color=e[2], mfc=e[2] if e[4] else "white")
              for e in REPR_ENGINES]
        fig.legend(hs, [e[1] for e in REPR_ENGINES], loc="upper center",
                   ncol=3, bbox_to_anchor=(0.53, 1.0), handletextpad=0.3,
                   columnspacing=1.4, handlelength=1.0)
        J.save(fig, outdir, "fig_starpath")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=str(RES / "figs"))
    args = ap.parse_args()
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    p3csv, _ = ensure_cascade_csvs()
    fig_concept(outdir)
    fig_geometry(outdir)
    slope = fig_scaling(outdir)
    fig_growth(outdir)
    fig_prediction(outdir, p3csv)
    if (RES / "e3_audit_recency.csv").exists():
        fig_decomp(outdir)
    if (RES / "e4_app_split.csv").exists():
        fig_doublegyre(outdir)
    if (RES / "e2_locality.csv").exists():
        s2 = fig_locality(outdir)
        print(f"locality slope in edit size: {s2:.3f}")
    if (RES / "e6_stats_r5.csv").exists():
        fig_repr(outdir)
        fig_starpath(outdir)
    print(f"figures written to {outdir}; Inc scaling slope {slope:.3f}")


if __name__ == "__main__":
    main()
