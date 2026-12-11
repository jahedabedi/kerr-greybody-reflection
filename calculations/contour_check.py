"""Compare two displaced contours to the unscaled real-axis flux at j=0.998."""
import csv
from concurrent.futures import ProcessPoolExecutor
from compare import DATA, dominant, rates
from kerr_far_tail import lam_sep, lnP_numeric


def evaluate(node):
    x, real_log = node
    j = 0.998
    lam = lam_sep(-2, 2, 2, j*x/2)
    estimates = []
    for eta, end in ((7.5, 55.), (10., 70.)):
        log_scaled, _ = lnP_numeric(x, j, 2, 2, eta, xs1=end, lam=lam)
        estimates.append(log_scaled-rates(j)[0]*x)
    return dict(x=x, real_log=real_log, log_contour_1=estimates[0], log_contour_2=estimates[1],
                real_minus_1=real_log-estimates[0], real_minus_2=real_log-estimates[1])


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(evaluate, sorted(dominant()[0.998].items())))
    with (DATA/"rapid_spin_contour.csv").open("w", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(row)
