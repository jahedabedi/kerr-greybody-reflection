"""Repeat the j=0.998 real-axis measurements at two precisions and matching radii."""
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from mpmath import mp

from mp_real_axis_teukolsky import default_dps, default_R, teukolsky_reflectivity

OUTPUT = Path(__file__).parent / "data" / "rapid_spin.csv"

def integrate(x):
    j = "0.998"
    dps = default_dps(x)
    radius = default_R(x, dps)
    first = teukolsky_reflectivity(j, x, 2, 2, dps=dps, R=radius)
    repeat = teukolsky_reflectivity(j, x, 2, 2, dps=dps+32, R=1.2*radius, theta=0.32)
    with mp.workdps(dps+32):
        log_r = repeat["ln_1mGamma"]
        change = abs(log_r-first["ln_1mGamma"])
        flux_diff = abs(log_r-repeat["ln_1mGamma_hor"])
        assert max(change, flux_diff) < mp.mpf("1e-28")
        return dict(j=j, x=x, dps=dps, refined_dps=dps+32,
                    radius=radius, refined_radius=1.2*radius,
                    lnR=mp.nstr(log_r, 36), change=mp.nstr(change, 6),
                    flux_difference=mp.nstr(flux_diff, 6),
                    angular_difference=mp.nstr(repeat["A_leaver_minus_spectral"], 6))

if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(integrate, (12, 18, 24, 36, 40, 70, 85)))
    temp = OUTPUT.with_suffix(".tmp")
    with temp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(OUTPUT)
    for row in rows:
        print(row)
