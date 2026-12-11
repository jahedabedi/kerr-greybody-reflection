#!/usr/bin/env python
"""Driver: arbitrary-precision real-axis benchmark nodes with stability variations (dps, R_match, step size).
Writes out/mp_nodes.json.   Usage: python run_mp_benchmark.py [nproc]"""
import sys, json, time
from multiprocessing import Pool
from mpmath import mp
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import mp_real_axis_teukolsky as T
import os as _os; _os.makedirs("out", exist_ok=True)   # intermediates of the benchmark chain live in ./out (released copies: data/)

NODES = [(2, 2, j, x) for j in ("0.7", "0.9", "0.99") for x in ("3", "6", "10", "20", "40", "70", "85")]
NODES += [(l, m, "0.9", x) for (l, m) in ((2, 0), (2, -2), (3, 3)) for x in ("10", "40")]
VARIANTS = ("base", "dps+", "R*1.4", "steps")

def task(a):
    l, m, j, x, var = a
    dps = T.default_dps(x); R0 = T.default_R(x, dps); kw = dict(dps=dps, R=R0)
    if var == "dps+": kw["dps"] = dps+max(30, int(0.25*dps))
    if var == "R*1.4": kw["R"] = 1.4*R0
    if var == "steps":
        kw.update(theta=0.25, phi=5.0)
    o = T.teukolsky_reflectivity(j, x, l, m, **kw)
    if var == "steps":                       # also halve the Frobenius evaluation radius
        o = T.teukolsky_reflectivity(j, x, l, m, t0_frac=0.5*o["t0_frac"], lam=o["lam"], **kw) | {k: o[k] for k in ("A", "A_spectral", "A_leaver_minus_spectral", "A_spectral_basis_change")}
    with mp.workdps(o["dps"]):
        return dict(l=l, m=m, j=j, x=x, variant=var, dps=o["dps"], R=float(o["R"]), theta=o["theta"], phi=o["phi"], t0_frac=o["t0_frac"],
                    ln=mp.nstr(o["ln_1mGamma"], o["dps"]), ln_hor=mp.nstr(o["ln_1mGamma_hor"], o["dps"]),
                    flux_balance=mp.nstr(o["ln_1mGamma_hor"]-o["ln_1mGamma"], 5), A=mp.nstr(o["A"], 50), lam=mp.nstr(o["lam"], 50),
                    dA=mp.nstr(o["A_leaver_minus_spectral"], 4), dA_basis=mp.nstr(o["A_spectral_basis_change"], 4),
                    nsteps=o["nsteps"], nterm_max=o["nterm_max"], canc=o["cancellation_digits"], asym=o["asym_log10_err"],
                    asym_terms=list(o["asym_terms"]), seconds=o["seconds"])

if __name__ == "__main__":
    nproc = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    jobs = [(l, m, j, x, v) for (l, m, j, x) in NODES for v in VARIANTS]
    jobs.sort(key=lambda t: -float(t[3])); t0 = time.time(); rows = []
    with Pool(nproc) as p:
        for r in p.imap_unordered(task, jobs, chunksize=1):
            rows.append(r); print(f"{time.time()-t0:7.0f}s  ({r['l']},{r['m']}) j={r['j']} x={r['x']} {r['variant']:6s} dps={r['dps']} ln={r['ln'][:24]} flux={r['flux_balance']} asym=1e{r['asym']:.0f} [{r['seconds']:.0f}s]", flush=True)
            json.dump(rows, open("out/mp_nodes.json.tmp", "w"), indent=1)
    json.dump(rows, open("out/mp_nodes.json", "w"), indent=1)
    print("done", len(rows), f"{time.time()-t0:.0f}s")
