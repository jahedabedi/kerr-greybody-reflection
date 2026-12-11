"""Compute spin-resolved partial-wave log ratios and render the manuscript figure."""
import csv
from collections import defaultdict
from math import acos, sqrt
from pathlib import Path

from plot_fig_mode_ratios import main as draw_figure

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"


def read_modes(filename, column, spin, m_values):
    values = defaultdict(dict)
    with (DATA / filename).open() as f:
        for row in csv.DictReader(f):
            m = int(row["m"])
            if float(row["j"]) != spin or m not in m_values or int(row.get("l", m)) != m:
                continue
            k = float(row.get("k") or row["2Mw"])
            if m in values[k]:
                raise ValueError(f"Repeated mode {m} at {k} in {filename}")
            values[k][m] = float(row[column])
    return values


def comparisons(spin, start_m, method, values):
    target = 2 * spin * acos(spin) / sqrt(1-spin**2)
    rows = []
    for k, modes in sorted(values.items()):
        c = spin*k/2
        for m in [start_m, start_m+1]:
            if m not in modes or m+1 not in modes:
                continue
            first = modes[m+1]-modes[m]
            second = None
            if m+2 in modes:
                second = (modes[m+2]-modes[m+1])-first
            rows.append(dict(j=spin, k=k, c=c, m=m, method=method, L=first, A=target,
                             c_times_L_minus_A=c*(first-target), K=second,
                             c_times_K=None if second is None else c*second))
    return rows


def main():
    series = [
        (.9, 2, "archive-window", "kerr_far_tail_window.csv", "lnP_win"),
        (.9, 2, "archive-series", "kerr_far_tail_highk.csv", "lnP_num"),
        (.9, 2, "archive-real", "mp_benchmark.csv", "ln_1mGamma_mp"),
        (.8, 3, "new-series-1", "new_contour.csv", "lnP_eta7p5"),
        (.8, 3, "new-series-2", "new_contour.csv", "lnP_eta10"),
        (.8, 3, "new-window-1", "new_window.csv", "lnP_T300"),
        (.8, 3, "new-window-2", "new_window.csv", "lnP_T450"),
        (.8, 3, "new-real", "new_real.csv", "lnR"),
        (.8, 3, "new-real-refined", "new_real_refined.csv", "lnR"),
    ]
    rows = []
    for j, m, method, filename, column in series:
        values = read_modes(filename, column, j, range(m, m+3))
        rows.extend(comparisons(j, m, method, values))
    with (DATA / "mode_ratios.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    draw_figure()


if __name__ == "__main__":
    main()
