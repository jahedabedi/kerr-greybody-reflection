"""Extract finite-window decay rates from unscaled, real-axis log reflectivities."""
from pathlib import Path
import csv
import cmath
import math

DATA = Path(__file__).resolve().parent / "data"
SPINS = (0.7, 0.9, 0.99, 0.998)
HIGH = (40, 70, 85)

def read_rows(name):
    with (DATA / name).open() as stream:
        return list(csv.DictReader(stream))

def dominant():
    nodes = {j: {} for j in SPINS}
    for row in read_rows("mp_benchmark.csv"):
        if row["l"] == row["m"] == "2":
            nodes[float(row["j"])][int(row["2Mw"])] = float(row["ln_1mGamma_mp"])
    for row in read_rows("rapid_spin.csv"):
        nodes[float(row["j"])][int(row["x"])] = float(row["lnR"])
    return nodes

def rates(j):
    h = math.sqrt(1-j*j)
    angle = math.acos(j)
    b_geo = 3*math.pi + 2*j + 2*angle/h
    b_horizon = 2*math.pi*(1+h)/h
    return b_geo, b_horizon

def leading_log(j, x):
    h = math.sqrt(1-j*j)
    return (math.log(9*math.pi/4096) - 10*math.log(j) + 4*j*math.acos(j)/h
            -5*math.log(x/2) - rates(j)[0]*x)

def rate_estimate(nodes, xs):
    """Eliminate both the constant and the power in y=constant-B*x-p*log(x)."""
    x1, x2, x3 = xs
    def secants(a, b):
        return (nodes[a]-nodes[b])/(b-a), math.log(b/a)/(b-a)
    slope12, log12 = secants(x1,x2)
    slope23, log23 = secants(x2,x3)
    p = (slope12-slope23)/(log12-log23)
    return slope23-p*log23, p

def check_geometry(j):
    # M=1, logarithms real on the exterior, with denominator 2M as in AW.
    h = math.sqrt(1-j*j)
    rp, rm = 1+h, 1-h
    a_plus, a_minus = rp/h, rm/h
    z = -1j*j
    rstar = z + a_plus*cmath.log((z-rp)/2) - a_minus*cmath.log((z-rm)/2)
    u = (a_plus*math.log(rp/2)-a_minus*math.log(rm/2))/2
    assert abs(rstar.real-u)<1e-12 and abs(-2*rstar.imag-rates(j)[0])<1e-12

def main():
    for j, nodes in dominant().items():
        check_geometry(j)
        mid = 24 if j==0.998 else 20
        wide = (mid,40,85)
        b,p = rate_estimate(nodes,HIGH)
        b_wide,p_wide = rate_estimate(nodes,wide)
        held = nodes[70] - (nodes[40]-b_wide*30-p_wide*math.log(70/40))
        b_geo,b_h = rates(j)
        print(f"{j:.3f}: B(wide)={b_wide:.8f}, B(high)={b:.8f}, p(high)={p:.5f}, "
              f"2D={b_geo:.8f}, B_H={b_h:.8f}, held-out delta logR(70)={held:+.6g}")
        if j==0.998:
            for x in sorted(nodes):
                log0=leading_log(j,x)
                corr=37/(6*j*x)
                print(f"  x={x:2d}  logR={nodes[x]:.9f}  logR-logR0={nodes[x]-log0:.8f}"
                      f"  residual after 37/(12c)={nodes[x]-log0-corr:.8f}")
            print("fixed-normalization change, x=12 to 85:",
                  (nodes[85]-nodes[12])/math.log(10),-b_h*(85-12)/math.log(10))
    refined={int(r["m"]):float(r["lnR"]) for r in read_rows("new_real_refined.csv") if r["k"]=="100"}
    print("j=.8, x=100: L3, L4, double ratio:",
          refined[4]-refined[3], refined[5]-refined[4],
          math.exp(refined[3]+refined[5]-2*refined[4]))

if __name__=="__main__":
    main()
