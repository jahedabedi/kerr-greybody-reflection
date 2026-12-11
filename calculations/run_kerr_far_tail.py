"""Driver: Kerr gravitational far tail on the near-branch-point contour, 2M omega up to 1000, against the leading-order
closed form (manuscript Table: tab:kerrlaw; Letter Fig. 1).  Two contours per node: (eta, xs1) = (7.5, 55), (10, 70) for m >= 0; amplitude-balanced depths (kerr_far_tail.balanced_eta) for m < 0.
Output: data/kerr_far_tail_highk.csv.   ~10 min on 10 cores.   Usage: python simulations/run_kerr_far_tail.py [--quick]"""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kerr_far_tail as kf, kerr_teukolsky_contour as kt
DATA = Path(__file__).resolve().parent / "data"

def node(args):
    j, l, m, om = args
    a = j*kf.Mk; lam = kf.lam_sep(-2, l, m, a*om)
    e1, e2 = (7.5, 10.0) if m >= 0 else (kf.balanced_eta(om, j, l, m, 55.0), kf.balanced_eta(om, j, l, m, 70.0)+2.5)
    l1, _ = kf.lnP_numeric(om, j, l, m, e1, xs1=55.0, lam=lam); l2, _ = kf.lnP_numeric(om, j, l, m, e2, xs1=70.0, lam=lam)
    q = kf.Q_INDEX[(l, m)]
    return dict(j=j, l=l, m=m, k=om, d=kt.kerr_scales(j)[0], eta1=e1, eta2=e2, lnP_num=l2, two_path_diff=abs(l1-l2), lam=lam,
                q_numeric=lam/(2*a*om)+m, q=q, lam_minus_asym=lam-kf.lam_asymptotic(-2, q, m, a*om),
                lnP_lead_exactC2=kf.lnP_leading(om, j, l, m, lam=lam), lnP_lead_closed=kf.lnP_leading(om, j, l, m, closed_C2=True))

if __name__ == "__main__":
    quick = "--quick" in sys.argv
    K22 = [40, 55, 70, 85, 120, 170, 250, 350, 500, 700, 1000]; KO = [40, 85, 170, 350, 700]
    if quick: K22, KO = [40, 85], [40]
    jobs = [(j, 2, 2, float(k)) for j in (0.3, 0.5, 0.7, 0.9, 0.99) for k in K22]
    jobs += [(j, 2, -2, float(k)) for j in (0.7, 0.9, 0.99) for k in KO]
    jobs += [(0.9, l, m, float(k)) for (l, m) in [(3, 3), (4, 4), (2, 0), (3, -3)] for k in KO]
    jobs.sort(key=lambda t: -t[3]); t0 = time.time()
    with Pool(10) as p: rows = p.map(node, jobs, chunksize=1)
    df = pd.DataFrame(rows).sort_values(["l", "m", "j", "k"]); df["resid_exactC2"] = df.lnP_num-df.lnP_lead_exactC2; df["resid_closed"] = df.lnP_num-df.lnP_lead_closed
    if quick:   # compare with the shipped file instead of overwriting it
        ref = pd.read_csv(DATA/"kerr_far_tail_highk.csv").merge(df[["j", "l", "m", "k", "lnP_num"]], on=["j", "l", "m", "k"], suffixes=("", "_new"))
        print(f"quick: {len(ref)} nodes recomputed in {time.time()-t0:.0f}s, max |lnP - shipped| = {(ref.lnP_num-ref.lnP_num_new).abs().max():.2e}")
    else:
        df.to_csv(DATA/"kerr_far_tail_highk.csv", index=False); print(f"wrote {len(df)} rows in {time.time()-t0:.0f}s")
