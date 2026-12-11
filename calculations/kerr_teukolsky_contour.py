"""Kerr gravitational (Teukolsky s=-2) reflectivity 1-Gamma at arbitrary (high) real frequency, units 2M = 1.

Method: integrate psi = Delta^{s/2}(r^2+a^2)^{1/2} R (psi'' + Q psi = 0 in r_*) along the complex contour r_* = t - i h,
|h| < d(a) = Im r_*(ia); decompose at r_* = 200 into the asymptotic series R ~ Y_in e^{-i om r*}/r + Y_out r^3 e^{i om r*}
(series coefficients generated algorithmically from the polynomial form of the radial equation); energy reflectivity
    1 - Gamma = |C|^2 |Y_out|^2 / (256 om^8 |Y_in|^2),   |C|^2 = Teukolsky-Starobinsky constant,
    Gamma     = (2 M r+)^5 k (k^2+4 eps^2)(k^2+16 eps^2) |Y_hole|^2 / (om^5 |Y_in|^2),  eps = sqrt(M^2-a^2)/(4 M r+),
with Y_hole = 1 (R -> Delta^2 e^{-i k r*} at the horizon).  Checks performed: (i) a = 0 reproduces the Regge-Wheeler
1-Gamma to 1e-6 over 4 decades; (ii) |R|^2 + Gamma = 1 to 1e-5..1e-7 for j = 0.7, 0.9, 0.99, m = +-2 including the
superradiant regime; (iii) Oshita's Table I values T22 = 0.057, 0.045, 0.019 (j = 0.7, 0.9, 0.99) are reproduced by
window fits (0.0573, 0.0448, 0.0195); (iv) two contours agree to < 1e-4 in ln(1-Gamma) at every point of the band.
The angular constant A_{slm}(a om) comes from a spectral method in the spin-weighted spherical harmonic basis.

Package note: function bodies are verbatim copies of the solver used in the session (numerics unchanged).
Only the command-line block at the bottom is new.  Import from a driver with
    sys.path.insert(0, str(Path(__file__).resolve().parent)); import kerr_teukolsky_contour
"""
import numpy as np
from scipy.integrate import solve_ivp
Mk = 0.5
def kerr_scales(j):
    a=j*Mk; rp=Mk+np.sqrt(Mk**2-a**2); rm=Mk-np.sqrt(Mk**2-a**2)
    A=(rp**2+a**2)/(rp-rm); B=(rm**2+a**2)/(rp-rm)
    # r_*(ia) continued from real r>r_+ through upper half plane
    d = a + A*(np.pi-np.arctan2(a,rp)) - B*(np.pi-np.arctan2(a,rm))      # Im r_*(ia)
    # Im of I = \int dr/Delta = ln((r-r_+)/(r-r_-))/(r_+-r_-)  at r=ia
    ImI = ((np.pi-np.arctan2(a,rp)) - (np.pi-np.arctan2(a,rm)))/(rp-rm)
    TH = (rp-rm)/(4*np.pi*(rp**2+a**2))
    OmH = a/(rp**2+a**2)
    return d, ImI, TH, OmH


def ang_eig_s(s,l,m,c,N=60):
    """Teukolsky angular constant A_{slm}(c=a*omega): eigenvalue of diag(L(L+1)-s(s+1)) - c^2 C^2 + 2 c s C,
    C = cos(theta) in the spin-weighted spherical harmonic basis."""
    lmin=max(abs(s),abs(m)); Ls=np.arange(lmin,lmin+N); C=np.zeros((N,N))
    for i in range(N):
        L=Ls[i]
        C[i,i]= -s*m/(L*(L+1)) if L>0 else 0.0
        if i<N-1:
            L1=L+1; C[i,i+1]=C[i+1,i]=np.sqrt((L1**2-m**2)*(L1**2-s**2))/(L1*np.sqrt((2*L1-1)*(2*L1+1)))
    H=np.diag(Ls*(Ls+1.0)-s*(s+1))-c*c*(C@C)+2*c*s*C
    return np.sort(np.linalg.eigvalsh(H))[l-lmin]


def teuk_series(om,a,m,s,lam,eps,K=40):
    from numpy.polynomial import polynomial as Pl
    M=Mk
    D=np.array([a*a,-1.0,1.0]); Dp=np.array([-1.0,2.0]); S=np.array([a*a,0.0,1.0])
    Kp=om*S+np.array([-a*m,0.0,0.0])
    V2=Pl.polymul(D,Pl.polysub(Pl.polymul(Kp,Kp),2j*s*Pl.polymul(np.array([-M,1.0]),Kp)))
    V2=Pl.polyadd(V2,Pl.polymul(Pl.polymul(D,D),np.array([-lam,4j*s*om])))
    D2=Pl.polymul(D,D); D3=Pl.polymul(D2,D)
    def op(n):
        out={}
        def add(poly,shift):
            for j,cf in enumerate(poly):
                if cf!=0: out[n+shift+j]=out.get(n+shift+j,0)+cf
        w=1j*eps*om
        add(n*(n-1)*D3,-2); add(2*w*n*Pl.polymul(D2,S),-1)
        add(w*Pl.polymul(D,Pl.polysub(Pl.polymul(np.array([0,2.0]),D),Pl.polymul(S,Dp))),0)
        add((w*w)*Pl.polymul(D,Pl.polymul(S,S)),0)
        add((s+1)*n*Pl.polymul(D2,Dp),-1); add((s+1)*w*Pl.polymul(Pl.polymul(D,Dp),S),0)
        add(V2,0)
        return out
    p = -2*s-1 if eps>0 else -1
    ops=[op(p-k) for k in range(K+1)]
    top=max(ops[0].keys())
    assert abs(ops[0].get(top,0))<1e-9*(1+om**2), ("top",ops[0].get(top))
    assert abs(ops[0].get(top-1,0))<1e-9*(1+om**2)*10, ("indicial",ops[0].get(top-1))
    a_=[1.0+0j]
    for k in range(1,K+1):
        P=top-1-k
        rhs=sum(a_[kp]*ops[kp].get(P,0) for kp in range(k))
        a_.append(-rhs/ops[k][P])
    return p,np.array(a_)


def eval_series(p,coef,r):
    n=np.arange(len(coef)); terms=coef*r**(p-n.astype(float))
    kmin=int(np.argmin(np.abs(terms[1:])))+1
    u=terms[:kmin+1].sum(); du=((p-n[:kmin+1])*coef[:kmin+1]*r**(p-n[:kmin+1]-1.0)).sum()
    return u,du   # R/e^{i eps om r*} and its r-derivative


def teuk_amp(om,j,l,m,h,s=-2,xs0=None,xs1=400.0,rtol=1e-13):
    """Integrate psi = Delta^{s/2} (r^2+a^2)^{1/2} R  (psi'' + Q psi = 0 in r_*) along r_* = t - i h from the horizon
    (pure ingoing, R -> Delta^2 e^{-i k r_*}) and decompose at infinity into Y_in e^{-i om r*}/r + Y_out r^3 e^{i om r*}.
    Returns Y_in, Y_out, lam, k."""
    if s != -2: raise ValueError("this routine implements the s = -2 horizon condition R ~ Delta^2 e^(-i k r_*) and the s = -2 flux conversion; other spin weights are not supported")
    a=j*Mk; rp=Mk+np.sqrt(Mk**2-a**2); rm=Mk-np.sqrt(Mk**2-a**2)
    A=(rp**2+a**2)/(rp-rm); B=(rm**2+a**2)/(rp-rm)
    OmH=a/(rp**2+a**2); k=om-m*OmH
    lam=ang_eig_s(s,l,m,a*om)+a*a*om*om-2*a*m*om
    if xs0 is None: xs0=-30.0*max(A,1.0)
    s0=xs0-1j*h
    def Qfun(r):
        D=r*r-r+a*a; S=r*r+a*a; K=S*om-a*m
        G=s*(r-Mk)/S+r*D/S**2
        dGdr=s/S-2*s*(r-Mk)*r/S**2+(D+r*(2*r-1))/S**2-4*r*r*D/S**3
        return (K*K-2j*s*(r-Mk)*K+D*(4j*s*om*r-lam))/S**2-G*G-(D/S)*dGdr
    def rhs(t,y):
        d=y[2]; r=rp+d; D=d*(d+rp-rm); S=r*r+a*a
        return [y[1], -Qfun(r)*y[0], D/S]
    # horizon start: R = Delta^2 e^{-ik r*} (leading order); psi = Delta^{s/2} S^{1/2} R
    d0=np.exp((s0-rp+B*np.log(rp-rm))/A)
    r0=rp+d0; D0=d0*(d0+rp-rm); S0=r0*r0+a*a
    R0=D0**2*np.exp(-1j*k*s0); dR0=R0*(2*(2*r0-1)/D0-1j*k*S0/D0)          # dR/dr
    psi0=D0**(s/2)*np.sqrt(S0)*R0
    # dpsi/dr* = F d/dr[ D^{s/2} S^{1/2} R ]
    F0=D0/S0
    dpsi0=F0*(D0**(s/2)*np.sqrt(S0)*dR0 + R0*( (s/2)*D0**(s/2-1)*(2*r0-1)*np.sqrt(S0) + D0**(s/2)*r0/np.sqrt(S0) ))
    sol=solve_ivp(rhs,(xs0,xs1),[psi0,dpsi0,d0],method="DOP853",rtol=rtol,atol=1e-300)
    if not (sol.success and abs(sol.t[-1]-xs1)<1e-9): raise RuntimeError(f"ODE integration failed/partial: {sol.message} (reached {sol.t[-1]})")
    psi,dpsi,r=sol.y[0,-1],sol.y[1,-1],rp+sol.y[2,-1]
    D=r*r-r+a*a; S=r*r+a*a; F=D/S; s1=xs1-1j*h
    cols=[]
    for eps in (-1,1):
        p,cf=teuk_series(om,a,m,s,lam,eps)
        u,du=eval_series(p,cf,r)                    # R = e^{i eps om r*} u(r)
        ph=np.exp(1j*eps*om*s1)
        Rv=ph*u; dRv=ph*(1j*eps*om*S/D*u+du)
        pv=D**(s/2)*np.sqrt(S)*Rv
        dpv=F*(D**(s/2)*np.sqrt(S)*dRv + Rv*((s/2)*D**(s/2-1)*(2*r-1)*np.sqrt(S)+D**(s/2)*r/np.sqrt(S)))
        cols.append((pv,dpv))
    Mat=np.array([[cols[0][0],cols[1][0]],[cols[0][1],cols[1][1]]])
    Yin,Yout=np.linalg.solve(Mat,np.array([psi,dpsi]))
    return Yin,Yout,lam,k,a,rp,rm


def TS_C2(om,a,m,lam):
    return ((lam+2)**2+4*a*om*m-4*a*a*om*om)*(lam**2+36*a*om*m-36*a*a*om*om)+(2*lam+3)*(96*a*a*om*om-48*a*om*m)+144*om*om*(Mk**2-a*a)


def teuk_lnR2(om,j,l,m,h,**kw):
    Yin,Yout,lam,k,a,rp,rm=teuk_amp(om,j,l,m,h,**kw)
    return np.log(TS_C2(om,a,m,lam))+2*np.log(abs(Yout))-np.log(256)-8*np.log(om)-2*np.log(abs(Yin)), Yin, Yout


def robust_point(om,j,l,m,xs1=200.0,ratio_guess=None):
    """Compute ln(1-G) on two trial contours; returns (ln, h_used, |difference|, ratio |Yout/Yin|).

    NOTE (v7): both trial depths are clipped to |h| <= 0.9 d. Where the target depth h* lies beyond the bound the two
    contours coincide and the returned difference is exactly zero -- it is then NOT an independent check. The released
    band files keep this behaviour for bit-reproducibility; run_kerr_band_validation.py recomputes every band node on
    two genuinely distinct contours (see manuscript Appendix A)."""
    d=kerr_scales(j)[0]
    if ratio_guess is None:
        ln0,Yin,Yout=teuk_lnR2(om,j,l,m,0.0,xs1=xs1); ratio_guess=abs(Yout/Yin)
    # want rho = ratio r^4 e^{2 om h} ~ 1e-2
    hstar=(np.log(1e-2)-np.log(ratio_guess*xs1**4))/(2*om)
    hs=[min(0.9*d,max(-0.9*d,hstar+dh)) for dh in (0.0,0.6)]
    vals=[]
    for h in hs:
        ln1,Yin,Yout=teuk_lnR2(om,j,l,m,h,xs1=xs1); vals.append(ln1); ratio=abs(Yout/Yin)
    return vals[0],hs[0],abs(vals[0]-vals[1]),ratio


def _demo():
    """Original __main__ demo of the session (prints far-tail fits)."""
    for j in (0.7, 0.9, 0.99):
        d, ImI, TH, OmH = kerr_scales(j)
        for m in (2, -2):
            ws = np.array([9., 12., 15., 18., 22., 26., 30.])
            ln = np.array([robust_point(w, j, 2, m)[0] for w in ws])
            X = np.vstack([np.ones(len(ws)), -ws, np.log(ws)]).T
            c = np.linalg.lstsq(X, ln, rcond=None)[0]
            print(f"j={j} m={m:+d}: far-tail T = {1/c[1]:.4f}  (T_inf = {1/(4*d):.4f}, T_H = {TH:.4f}), power p = {c[2]:.2f}")


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="ln(1-Gamma) of Kerr gravitational (Teukolsky s=-2) perturbations (units 2M=1).")
    p.add_argument("--om", type=float, nargs="+", default=[12.0]); p.add_argument("--j", type=float, default=0.9)
    p.add_argument("--l", type=int, default=2); p.add_argument("--m", type=int, default=2)
    p.add_argument("--mode", choices=["fixed", "robust"], default="fixed",
                   help="fixed: two fixed contours h=0.955d and 0.91d, xs1=60 (tail settings); "
                        "robust: robust_point() adaptive two-contour test, xs1=200 (band settings)")
    p.add_argument("--demo", action="store_true", help="run the original demo")
    a = p.parse_args()
    if a.demo: _demo()
    else:
        d = kerr_scales(a.j)[0]
        for w in a.om:
            if a.mode == "fixed":
                v1 = teuk_lnR2(w, a.j, a.l, a.m, 0.955*d, xs1=60.0)[0]; v2 = teuk_lnR2(w, a.j, a.l, a.m, 0.91*d, xs1=60.0)[0]
                print(f"j={a.j} ({a.l},{a.m}) 2Mw={w}: ln(1-Gamma) = {v1:.12f}  two-contour |diff| = {abs(v1-v2):.2e}")
            else:
                v, h, ag, rg = robust_point(w, a.j, a.l, a.m)
                print(f"j={a.j} ({a.l},{a.m}) 2Mw={w}: ln(1-Gamma) = {v:.12f}  h = {h:.4f}  two-contour |diff| = {ag:.2e}")
