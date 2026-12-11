"""Mode-ratio figure of the Letter (fig_mode_ratios.pdf): co-rotating mode ratios against 1/c, c = a omega.

Reads data/mode_ratios.csv, written by analysis/compare_modes.py (this script does not recompute anything), and
draws
  (a) c [L_m - A(j)], L_m = ln(R_{m+1}/R_m), A(j) = 2 j arccos j / sqrt(1 - j^2): first-order prediction 5;
  (b) c K_m, K_m = L_{m+1} - L_m: first-order prediction 0.
The horizontal axis is 1/c, so the predicted limits are intercepts at zero. A top axis gives c. Filled markers and lines: window integrations (archive-window for
j = 0.9, new-window-2 for j = 0.8, as in the original figure); open markers: arbitrary-precision real-axis calculations
(archive-real at c = 18 for j = 0.9; new-real at c = 9.6 and 40 for j = 0.8). The real-axis point at c = 4.5 (j = 0.9)
lies outside the plotted range (1/c = 0.22) and is listed by the script. Insets enlarge c >= 70.

Outputs (next to the manuscript): fig_mode_ratios.pdf (vector, fonts embedded) and fig_mode_ratios.png (600 dpi).
Usage: python calculations/plot_fig_mode_ratios.py
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(__file__).resolve().parent / "data" / "mode_ratios.csv"

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 3, "ytick.major.size": 3, "xtick.direction": "out", "ytick.direction": "out",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600, "mathtext.fontset": "dejavusans",
})

# series: (spin, first m of the pair/triplet) -> colour, marker. Hue family = spin, shade = m.
STYLE = {(0.9, 2): ("#08306b", "o"), (0.9, 3): ("#4f8fc0", "D"),
         (0.8, 3): ("#a63603", "s"), (0.8, 4): ("#f0883e", "^")}
WINDOW = {0.9: "archive-window", 0.8: "new-window-2"}
REAL = {0.9: "archive-real", 0.8: "new-real"}
XMAX = 0.112           # covers c >= 8.9
ZOOM_C = 70.0          # insets show c >= ZOOM_C


def load():
    rows = []
    with DATA.open() as f:
        for r in csv.DictReader(f):
            row = dict(j=float(r["j"]), c=float(r["c"]), m=int(r["m"]), method=r["method"])
            for key in ("c_times_L_minus_A", "c_times_K"):
                row[key] = float(r[key]) if r[key] not in ("", None) else None
            rows.append(row)
    return rows


def series(rows, spin, m, method, key):
    pts = sorted((r["c"], r[key]) for r in rows
                 if r["j"] == spin and r["m"] == m and r["method"] == method and r[key] is not None)
    return [1.0 / c for c, _ in pts], [v for _, v in pts], [c for c, _ in pts]


def draw(ax, rows, key, small=False):
    s = 0.8 if small else 1.0
    for (spin, m), (col, mk) in STYLE.items():
        x, y, _ = series(rows, spin, m, WINDOW[spin], key)
        if x:
            ax.plot(x, y, color=col, marker=mk, ms=4.6 * s, lw=1.2 * s, mec="white", mew=0.5, zorder=3)
        x, y, _ = series(rows, spin, m, REAL[spin], key)
        if x:
            ax.plot(x, y, ls="none", marker=mk, ms=8.5 * s, mfc="none", mec=col, mew=1.1, zorder=4)


def main():
    rows = load()
    left_out = [(r["j"], r["c"], r["m"]) for r in rows
                if r["method"] in REAL.values() and 1.0 / r["c"] > XMAX and r["c_times_L_minus_A"] is not None]
    print("real-axis points outside the plotted range (j, c, m):", left_out)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.95))
    fig.subplots_adjust(left=0.075, right=0.985, top=0.775, bottom=0.145, wspace=0.25)
    panels = [
        ("(a)", r"Adjacent modes: $c\,[L_m-\mathcal{A}(j)]\to5$", r"$c\,[L_m-\mathcal{A}(j)]$",
         "c_times_L_minus_A", 5.0, (4.88, 6.98), (4.993, 5.175), "upper left", [5.0, 5.05, 5.1, 5.15]),
        ("(b)", r"Three modes: $c\,K_m\to0$", r"$c\,K_m$",
         "c_times_K", 0.0, (-0.045, 0.80), (-0.004, 0.066), "lower right", [0.0, 0.02, 0.04, 0.06]),
    ]
    for i, (ax, (letter, title, ylab, key, pred, ylim, zylim, zlabel, zyt)) in enumerate(zip(axes, panels)):
        draw(ax, rows, key)
        ax.axhline(pred, color="0.35", lw=0.9, ls=(0, (4, 3)), zorder=1)
        ax.set_xlim(-0.003, XMAX)
        ax.set_ylim(*ylim)
        ax.set_xlabel(r"$1/c = 1/(a\omega)$", labelpad=2)
        ax.set_ylabel(ylab, labelpad=2)
        ax.set_xticks([0, 0.025, 0.05, 0.075, 0.1])
        ax.set_xticklabels(["0", "0.025", "0.05", "0.075", "0.1"])
        top = ax.secondary_xaxis("top", functions=(lambda x: x, lambda x: x))
        cvals = [10, 15, 20, 40, 100]
        top.set_xticks([1.0 / c for c in cvals])
        top.set_xticklabels([str(c) for c in cvals])
        top.tick_params(labelsize=7.5, length=3, width=0.6, pad=1.5)
        top.set_xlabel(r"$c=a\omega$", labelpad=2)
        ax.text(-0.13, 1.255, letter, transform=ax.transAxes, fontsize=10, fontweight="bold", va="bottom")
        ax.text(-0.02, 1.255, title, transform=ax.transAxes, fontsize=9, va="bottom")
        ax.text(XMAX * 0.985, pred + 0.015 * (ylim[1] - ylim[0]), "first-order prediction",
                ha="right", va="bottom", fontsize=7, color="0.35")
        # inset: c >= ZOOM_C
        ins = ax.inset_axes([0.13, 0.43, 0.44, 0.51])
        draw(ins, rows, key, small=True)
        ins.axhline(pred, color="0.35", lw=0.8, ls=(0, (4, 3)), zorder=1)
        ins.set_xlim(0, 1.0 / ZOOM_C * 1.04)
        ins.set_ylim(*zylim)
        ins.set_yticks(zyt)
        ins.tick_params(labelsize=6.5, length=2, pad=1.5, width=0.5)
        for sp in ins.spines.values():
            sp.set_linewidth(0.5)
        ins.spines["top"].set_visible(True); ins.spines["right"].set_visible(True)
        ins.set_xticks([0, 0.005, 0.01])
        ins.set_xticklabels(["0", "0.005", "0.01"])
        xa, ha = (0.04, "left") if zlabel == "upper left" else (0.96, "right")
        ya, va = (0.95, "top") if zlabel == "upper left" else (0.16, "bottom")
        ins.text(xa, ya, r"$c\geq70$", transform=ins.transAxes, ha=ha, va=va, fontsize=7)
        ax.indicate_inset_zoom(ins, edgecolor="0.55", lw=0.6, alpha=1.0)
        if i == 0:      # series key in the empty lower-right region of (a)
            handles = [Line2D([], [], color=col, marker=mk, ms=4.6, lw=1.2, mec="white", mew=0.5,
                              label=rf"$j={spin}$, $m={m}$") for (spin, m), (col, mk) in STYLE.items()]
            ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=7.5,
                      handlelength=1.9, handletextpad=0.5, labelspacing=0.35, borderaxespad=0.2)
        else:           # method key in the empty lower-right region of (b)
            handles = [Line2D([], [], color="0.25", marker="o", ms=4.6, lw=1.2, mec="white", mew=0.5,
                              label="window integration"),
                       Line2D([], [], color="0.25", marker="o", ms=7.5, ls="none", mfc="none", mew=1.1,
                              label="real axis,\narbitrary precision")]
            ax.legend(handles=handles, loc="lower right", bbox_to_anchor=(1.0, 0.12), fontsize=7.5,
                      handlelength=1.9, handletextpad=0.5, labelspacing=0.6, borderaxespad=0.2)
    fig.savefig(ROOT / "fig_mode_ratios.pdf")
    fig.savefig(ROOT / "fig_mode_ratios.png", dpi=600)
    print("wrote", ROOT / "fig_mode_ratios.pdf", "and .png")
    return fig


if __name__ == "__main__":
    main()
