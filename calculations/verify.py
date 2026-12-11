"""Independent numerical and symbolic checks for the new Letter calculations."""
import csv
from pathlib import Path

import mpmath as mp
import sympy as sp

DATA = Path(__file__).resolve().parent / "data"


def rows(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))


def check_algebra():
    z, a, mass = sp.symbols("r a M", nonzero=True)
    dr = (z**2+a**2)/(z**2-2*mass*z+a**2)
    assert dr.subs(z, -sp.I*a) == 0
    assert sp.simplify(sp.diff(dr, z).subs(z, -sp.I*a)/2 + 1/(2*mass)) == 0
    H, P, refl, trans = sp.symbols("H P R T")
    ans = sp.solve([trans-1-sp.I*refl, H*refl-refl-(sp.I-refl)*P], [refl, trans])
    assert sp.cancel(ans[refl]-sp.I*P/(H+P-1)) == 0
    assert sp.cancel(ans[trans]-(H-1)/(H+P-1)) == 0


def unscaled_fluxes():
    raw = {}
    for row in rows("mp_benchmark.csv"):
        if row["m"] == row["l"] == "2":
            raw.setdefault(mp.mpf(row["j"]), {})[int(row["2Mw"])] = mp.mpf(row["ln_1mGamma_mp"])
    raw[mp.mpf("0.998")] = {int(r["x"]): mp.mpf(r["lnR"]) for r in rows("rapid_spin.csv")}
    return raw


def fit(flux, xs):
    matrix = mp.matrix([[1, -x, -mp.log(x)] for x in xs])
    return mp.lu_solve(matrix, mp.matrix([flux[x] for x in xs]))


def main():
    check_algebra()
    mp.mp.dps = 70
    for j, flux in unscaled_fluxes().items():
        sigma = mp.sqrt(1-j*j)
        rp, rm = 1+sigma, 1-sigma
        z = -mp.j*j
        critical = z + rp/sigma*mp.log((z-rp)/2) - rm/sigma*mp.log((z-rm)/2)
        u = (rp*mp.log(rp/2)-rm*mp.log(rm/2))/(2*sigma)
        d = 3*mp.pi/2+j+mp.acos(j)/sigma
        assert abs(critical - (u-mp.j*d)) < mp.mpf("1e-65")
        mid = 24 if j==mp.mpf("0.998") else 20
        u0, b0, p0 = fit(flux, (mid, 40, 85))
        u1, b1, p1 = fit(flux, (40, 70, 85))
        assert abs((b1-2*d)/(2*d)) < mp.mpf("0.00024")
        held_out = flux[70]-(u0-b0*70-p0*mp.log(70))
        assert abs(held_out) < mp.mpf("0.019")
        if j == mp.mpf("0.998"):
            for rate in (2*d, 2*mp.pi*(1+sigma)/sigma):
                endpoints = mp.matrix([[1,-mp.log(x)] for x in (40,85)])
                intercept, power = mp.lu_solve(endpoints, mp.matrix([flux[x]+rate*x for x in (40,85)]))
                residual = flux[70] - (intercept-rate*70-power*mp.log(70))
                print("j=0.998 fixed rate, fitted power, held-out log residual:",
                      *(mp.nstr(v, 12) for v in (rate, power, residual)))
        print("j, B_high, p_high, B_geo, B_H, held-out log residual:",
              *(mp.nstr(v, 12) for v in (j,b1,p1,2*d,2*mp.pi*(1+sigma)/sigma,held_out)))
    for key in ("real_minus_1", "real_minus_2"):
        print(key, "maximum absolute log difference", max(abs(float(r[key])) for r in rows("rapid_spin_contour.csv")))
    # Independent reduction of the archived scaled fluxes at the two highest frequencies.
    windows = {}
    for row in rows("kerr_far_tail_window.csv"):
        x = float(row["k"])
        if row["l"]==row["m"]=="2" and x in (700,1000):
            windows.setdefault(mp.mpf(row["j"]), {})[int(x)] = mp.mpf(row["lnP_win"])
    for j, w in sorted(windows.items()):
        d = 3*mp.pi/2+j+mp.acos(j)/mp.sqrt(1-j*j)
        rel = abs((w[1000]-w[700]+5*mp.log(mp.mpf(1000)/700))/(300*2*d))
        print("window j, relative power-corrected rate difference:", float(j), mp.nstr(rel, 7))
        assert rel < mp.mpf("0.0000027")
    assert len(windows)==5


if __name__ == "__main__":
    main()
