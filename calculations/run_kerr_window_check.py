"""Driver: independent Liouville-Green window solver (kerr_window_lg.py) on the grid of run_kerr_far_tail.py plus
retrograde nodes up to 2M omega = 1000.  Two evaluations per node (T = 300 and T = 450 with a shifted depth).
Output: data/kerr_far_tail_window.csv (merged with the series-solver values where available).  ~12 min on 10 cores."""
import sys, time
from pathlib import Path
from multiprocessing import Pool
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kerr_far_tail as kf, kerr_window_lg as kw
DATA = Path(__file__).resolve().parent / "data"

def node(args):
    j, l, m, om = args
    v1, e1 = kw.lnP_window_balanced(om, j, l, m, 300.0, 0.0); v2, e2 = kw.lnP_window_balanced(om, j, l, m, 450.0, 1.5)
    lam = kf.lam_sep(-2, l, m, j*kf.Mk*om)
    return dict(j=j, l=l, m=m, k=om, lnP_win=v2, win_two_path=abs(v1-v2), eta_w1=e1, eta_w2=e2,
                lnP_lead_exactC2=kf.lnP_leading(om, j, l, m, lam=lam), lnP_lead_closed=kf.lnP_leading(om, j, l, m, closed_C2=True))

if __name__ == "__main__":
    K22 = [40, 55, 70, 85, 120, 170, 250, 350, 500, 700, 1000]; KO = [40, 85, 170, 350, 700, 1000]
    jobs = [(j, 2, 2, float(k)) for j in (0.3, 0.5, 0.7, 0.9, 0.99) for k in K22]
    jobs += [(j, 2, -2, float(k)) for j in (0.7, 0.9, 0.99) for k in KO]
    jobs += [(0.9, l, m, float(k)) for (l, m) in [(3, 3), (4, 4), (2, 0), (3, -3)] for k in KO]
    t0 = time.time()
    with Pool(10) as p: rows = p.map(node, jobs, chunksize=1)
    df = pd.DataFrame(rows); df["resid_exactC2"] = df.lnP_win-df.lnP_lead_exactC2; df["resid_closed"] = df.lnP_win-df.lnP_lead_closed
    ser = pd.read_csv(DATA/"kerr_far_tail_highk.csv")[["j", "l", "m", "k", "lnP_num", "two_path_diff"]].rename(columns={"lnP_num": "lnP_series", "two_path_diff": "series_two_path"})
    df = df.merge(ser, on=["j", "l", "m", "k"], how="left"); df["win_minus_series"] = df.lnP_win-df.lnP_series
    df.sort_values(["l", "m", "j", "k"]).to_csv(DATA/"kerr_far_tail_window.csv", index=False); print(f"wrote {len(df)} rows in {time.time()-t0:.0f}s")
