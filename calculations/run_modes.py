"""New fixed-spin scattering points used for the adjacent-mode comparison."""
import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def contour(job):
    import kerr_far_tail as solver
    j, k, m = job
    lam = solver.lam_sep(-2, m, m, j*k/2)
    values = [solver.lnP_numeric(k, j, m, m, eta, xs1=end, lam=lam)[0]
              for eta, end in [(7.5, 55), (10., 70)]]
    return dict(j=j, k=k, m=m, lam=lam, lnP_eta7p5=values[0], lnP_eta10=values[1])


def window(job):
    import kerr_far_tail as far
    import kerr_window_lg as solver
    j, k, m = job
    # The window phase uses the oblate angular index, while computing lambda numerically.
    far.Q_INDEX[(m, m)] = m-3
    v1, eta1 = solver.lnP_window_balanced(k, j, m, m, 300., 0.)
    v2, eta2 = solver.lnP_window_balanced(k, j, m, m, 450., 1.5)
    return dict(j=j, k=k, m=m, lnP_T300=v1, lnP_T450=v2, eta1=eta1, eta2=eta2)


def real_axis(job, refined=False):
    from mp_real_axis_teukolsky import default_R, default_dps, mp, teukolsky_reflectivity
    j, k, m = job
    # Each calculation also evaluates the independent horizon flux at the same node.
    dps = default_dps(k)
    radius = default_R(k, dps)
    result = teukolsky_reflectivity(str(j), str(k), l=m, m=m,
                                    dps=dps + (30 if refined else 0),
                                    R=radius * (1.2 if refined else 1.0))
    with mp.workdps(result["dps"]):
        return dict(j=j, k=k, m=m, dps=result["dps"],
                    lnR=mp.nstr(result["ln_1mGamma"], 30),
                    lnR_flux=mp.nstr(result["ln_1mGamma_hor"], 30),
                    flux_log_difference=mp.nstr(abs(result["ln_1mGamma"]-result["ln_1mGamma_hor"]), 6),
                    angular_difference=mp.nstr(result["A_leaver_minus_spectral"], 6))


def real_axis_refined(job):
    return real_axis(job, refined=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=["contour", "real", "real_refined", "window"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    frequencies = {"real": [24, 100], "real_refined": [24, 100], "contour": [24, 100, 200, 400], "window": [100, 200, 400]}[args.method]
    evaluate = {"real": real_axis, "real_refined": real_axis_refined, "window": window, "contour": contour}[args.method]
    jobs = [(0.8, k, m) for k in frequencies for m in (3, 4, 5)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, jobs))
    destination = ROOT / "data" / f"new_{args.method}.csv"
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} nodes to {destination.name}")
