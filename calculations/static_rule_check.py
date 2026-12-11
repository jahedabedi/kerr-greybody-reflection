"""The static singularity rule evaluated for Kerr, against the Letter's rate and fluxes.

Basha, Itzhaki and Liram (arXiv:1808.02036) find, for scalar waves on static black
holes, a reflection amplitude ~ exp[-(beta + beta_in) omega / 2], where beta = 1/T_H
and beta_in <= 0 is the inverse temperature of the inner horizon.  The reflected
energy then falls at the rate beta + beta_in, which is four times the depth of the
curvature singularity r = 0 in the complex tortoise coordinate.

This script
  1. evaluates beta + beta_in with the two Kerr horizons and shows that it is 8 pi M
     at every spin, equal to four times the depth of r = 0;
  2. obtains both depths, of r = 0 and of r = -ia, by integrating dr_*/dr along a path
     that passes below both horizons, without using the closed forms;
  3. compares the two rates with the Hawking rate and with the archived real-axis
     fluxes: the free three-point fits of Table I, and the fixed-rate test of the
     Letter (endpoints x = 40 and 85, withheld point x = 70).

Units: M = 1 and x = 2 M omega, so a rate R in exp(-R M omega) is B = R/2 per unit x.
Requires mpmath.  Reads calculations/data/mp_benchmark.csv and rapid_spin.csv.
"""
import csv
from pathlib import Path

import mpmath as mp

DATA = Path(__file__).resolve().parent / "data"
mp.mp.dps = 50
PI = mp.pi


def rows(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def unscaled_fluxes():
    raw = {}
    for row in rows("mp_benchmark.csv"):
        if row["m"] == row["l"] == "2":
            raw.setdefault(mp.mpf(row["j"]), {})[int(row["2Mw"])] = mp.mpf(row["ln_1mGamma_mp"])
    raw[mp.mpf("0.998")] = {int(r["x"]): mp.mpf(r["lnR"]) for r in rows("rapid_spin.csv")}
    return raw


def geometry(j):
    """Horizon quantities and the closed-form rates at spin j (M = 1)."""
    sigma = mp.sqrt(1 - j*j)
    rp, rm = 1 + sigma, 1 - sigma
    a_plus, a_minus = 2*rp/(rp - rm), 2*rm/(rp - rm)
    beta = 4*PI*(rp*rp + j*j)/(rp - rm)        # 1/T_H
    beta_in = -4*PI*(rm*rm + j*j)/(rp - rm)    # inner horizon, negative
    depth = 3*PI/2 + j + mp.acos(j)/sigma      # D(j)
    return dict(sigma=sigma, rp=rp, rm=rm, a_plus=a_plus, a_minus=a_minus,
                beta=beta, beta_in=beta_in, D=depth)


def depth_by_integration(j, target):
    """-Im r_*(target), from integrating dr_*/dr below both horizons.

    The path starts at real r0 > r_+, where r_* is real, runs straight to -i/2 and then
    straight to the target.  Both segments stay in the closed lower half plane and cross
    Re r = r_+ and Re r = r_- below the real axis, so neither logarithm winds.
    """
    g = geometry(j)
    def drstar(r):
        return (r*r + j*j)/((r - g["rp"])*(r - g["rm"]))
    r0 = mp.mpf(3)
    waypoint = mp.mpc(0, "-0.5")
    if target == waypoint:
        value = mp.quad(drstar, [r0, waypoint])
    else:
        value = mp.quad(drstar, [r0, waypoint, target])
    return -mp.im(value)


def fit_free(flux, xs):
    matrix = mp.matrix([[1, -x, -mp.log(x)] for x in xs])
    return mp.lu_solve(matrix, mp.matrix([flux[x] for x in xs]))


def fixed_rate(flux, rate, ends=(40, 85), held=70):
    """Fix B, fit intercept and power to the two end points, predict the held point."""
    matrix = mp.matrix([[1, -mp.log(x)] for x in ends])
    intercept, power = mp.lu_solve(matrix, mp.matrix([flux[x] + rate*x for x in ends]))
    return power, flux[held] - (intercept - rate*held - power*mp.log(held))


def main():
    print("1. Rates in exp(-rate * M * omega); M = 1")
    print("   j      beta+beta_in   4*depth(r=0)   4*D(j)        1/T_H = beta")
    for text in ("0.3", "0.7", "0.9", "0.99", "0.998"):
        j = mp.mpf(text)
        g = geometry(j)
        static = g["beta"] + g["beta_in"]
        assert abs(static - 8*PI) < mp.mpf("1e-40")
        assert abs(g["beta"] - 4*PI*g["a_plus"]) < mp.mpf("1e-40")
        assert abs(g["beta_in"] + 4*PI*g["a_minus"]) < mp.mpf("1e-40")
        assert abs(g["a_plus"] - g["a_minus"] - 2) < mp.mpf("1e-40")
        d0 = depth_by_integration(j, mp.mpc(0, 0))
        dc = depth_by_integration(j, mp.mpc(0, -j))
        assert abs(d0 - 2*PI) < mp.mpf("1e-30"), d0
        assert abs(dc - g["D"]) < mp.mpf("1e-30"), dc
        assert static < 4*g["D"] < g["beta"]
        print(f"   {text:6s} {mp.nstr(static, 8):13s}  {mp.nstr(4*d0, 8):13s}  "
              f"{mp.nstr(4*dc, 8):12s}  {mp.nstr(g['beta'], 8)}")
    print("   8*pi =", mp.nstr(8*PI, 8), "  4*pi =", mp.nstr(4*PI, 8))

    # Ordering 8 pi < 4 D(j) < beta on a grid of spins, and the small-spin form of D.
    worst_low, worst_high = mp.inf, mp.inf
    for k in range(1, 1000):
        j = mp.mpf(k)/1000
        g = geometry(j)
        worst_low = min(worst_low, 4*g["D"] - 8*PI)
        worst_high = min(worst_high, g["beta"] - 4*g["D"])
    assert worst_low > 0 and worst_high > 0
    small = mp.mpf("0.001")
    ratio = (geometry(small)["D"] - 2*PI)/(PI*small**2/4)
    print("   8 pi < 4 D(j) < 1/T_H at 999 spins, j = 0.001 ... 0.999: holds;",
          "smallest margins", mp.nstr(worst_low, 4), "and", mp.nstr(worst_high, 4))
    print("   [D(j) - 2 pi] / (pi j^2 / 4) at j = 0.001:", mp.nstr(ratio, 8))

    print()
    print("2. Rates per unit x = 2 M omega against the real-axis fluxes")
    print("   j      B_high       2D(j)        4 pi       (B-2D)/2D     (B-4pi)/4pi")
    fluxes = unscaled_fluxes()
    for j in sorted(fluxes):
        g = geometry(j)
        _, b_high, p_high = fit_free(fluxes[j], (40, 70, 85))
        print(f"   {mp.nstr(j, 4):6s} {mp.nstr(b_high, 8):11s}  {mp.nstr(2*g['D'], 8):11s}  "
              f"{mp.nstr(4*PI, 8):9s}  {mp.nstr((b_high - 2*g['D'])/(2*g['D']), 3):12s}  "
              f"{mp.nstr((b_high - 4*PI)/(4*PI), 3)}   p_high = {mp.nstr(p_high, 4)}")

    print()
    print("3. Fixed-rate test: fit intercept and power at x = 40 and 85, predict x = 70")
    print("   j      rule        B            fitted power   log residual at x = 70")
    for j in sorted(fluxes):
        g = geometry(j)
        for name, rate in (("geometric", 2*g["D"]), ("static", 4*PI), ("Hawking", g["beta"]/2)):
            power, residual = fixed_rate(fluxes[j], rate)
            print(f"   {mp.nstr(j, 4):6s} {name:10s}  {mp.nstr(rate, 8):11s}  "
                  f"{mp.nstr(power, 6):13s}  {mp.nstr(residual, 4)}")


if __name__ == "__main__":
    main()
