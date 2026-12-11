"""Kerr gravitational far tail at arbitrary real frequency on the near-branch-point contour (v9), units 2M = 1.

The contour r_* = t - i h is placed at depth h = d - eta/omega, a fixed number eta of radians above the image of the
branch point r = -ia (d = |Im r_*(-ia)|).  On it the incident and reflected waves have comparable size, so
    P(omega) = e^{4 d omega} (1 - Gamma) = |C_TS|^2 |Y_out'/Y_in'|^2 e^{4 eta} / (256 omega^8)
is obtained without exponential dynamic range (the factors e^{-/+ omega h} are removed analytically; the radial
integration, horizon condition and asymptotic series are those of kerr_teukolsky_contour.py).  The angular constant is
computed in the cancellation-free form lambda = eig[diag(L(L+1)-s(s+1)) + c^2 (1 - C^2) + 2 c s C] - 2 m c with a basis
that grows with c = a omega.

Leading-order closed form (manuscript Sec. IV, Appendix D):
    1 - Gamma -> |C_TS|^2/(256 omega^8) * 2^{1-4 kappa} pi / Gamma(1/2 - 2 kappa)^2 * e^{4 Im F_b} (2 omega)^{-4 kappa} e^{-4 d omega},
    kappa = s/2 - (q-m)/4,
    Im F_b = [a m/(r_+ - r_-)] arccos(a/M) - (s/2) ln(2 M a) + [s + (q-m)/2] ln(2a) + kappa ln(2M).
For (l,m) = (2,2): 1 - Gamma -> 9 pi/(4096 j^10) exp[4 j arccos(j)/sqrt(1-j^2)] (M omega)^-5 exp[-4 M omega D(j)],
    D(j) = 3 pi/2 + j + arccos(j)/sqrt(1-j^2).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import gammaln, rgamma
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kerr_teukolsky_contour as kt
Mk = kt.Mk

Q_INDEX = {(2, 2): -1, (2, 1): 0, (2, 0): 1, (2, -1): 2, (2, -2): 3, (3, 3): 0, (3, 2): 1, (3, -3): 4, (4, 4): 1}   # q of A ~ -c^2 + 2 q c

def lam_sep(s, l, m, c, N=None):
    """lambda = A_{slm} + c^2 - 2 m c without the c^2 cancellation."""
    if N is None: N = int(max(80, 12*np.sqrt(abs(c)) + 0.6*abs(c) + 40))
    lmin = max(abs(s), abs(m)); Ls = np.arange(lmin, lmin+N); C = np.zeros((N, N))
    for i in range(N):
        L = Ls[i]; C[i, i] = -s*m/(L*(L+1)) if L > 0 else 0.0
        if i < N-1:
            L1 = L+1; C[i, i+1] = C[i+1, i] = np.sqrt((L1**2-m**2)*(L1**2-s**2))/(L1*np.sqrt((2*L1-1)*(2*L1+1)))
    H = np.diag(Ls*(Ls+1.0)-s*(s+1)) + c*c*(np.eye(N)-C@C) + 2*c*s*C
    return np.sort(np.linalg.eigvalsh(H))[l-lmin] - 2*m*c

def lam_asymptotic(s, q, m, c):
    """Casals-Ottewill-Warburton large-real-c expansion (through 1/c)."""
    return 2*(q-m)*c - 0.5*(q*q-m*m+2*s+1) - (q**3-m*m*q+q-2*s*s*(q+m))/(8*c)

def lnP_numeric(om, j, l, m, eta, s=-2, xs1=55.0, rtol=1e-13, lam=None):
    """ln[e^{4 d om}(1-Gamma)] from the radial integration at depth d - eta/om.  Returns (lnP, lam)."""
    if s != -2: raise ValueError("this routine implements the s = -2 horizon condition R ~ Delta^2 e^(-i k r_*) and the s = -2 flux conversion; other spin weights are not supported")
    a = j*Mk; rp = Mk+np.sqrt(Mk**2-a**2); rm = Mk-np.sqrt(Mk**2-a**2)
    A = (rp**2+a**2)/(rp-rm); B = (rm**2+a**2)/(rp-rm); OmH = a/(rp**2+a**2); k = om-m*OmH
    d = kt.kerr_scales(j)[0]; h = d-eta/om
    if lam is None: lam = lam_sep(s, l, m, a*om)
    xs0 = -30.0*max(A, 1.0); s0 = xs0-1j*h
    def Qfun(r):
        D = r*r-r+a*a; S = r*r+a*a; K = S*om-a*m
        G = s*(r-Mk)/S+r*D/S**2
        dGdr = s/S-2*s*(r-Mk)*r/S**2+(D+r*(2*r-1))/S**2-4*r*r*D/S**3
        return (K*K-2j*s*(r-Mk)*K+D*(4j*s*om*r-lam))/S**2-G*G-(D/S)*dGdr
    def rhs(t, y):
        dd = y[2]; r = rp+dd; D = dd*(dd+rp-rm); S = r*r+a*a
        return [y[1], -Qfun(r)*y[0], D/S]
    d0 = np.exp((s0-rp+B*np.log(rp-rm))/A); r0 = rp+d0; D0 = d0*(d0+rp-rm); S0 = r0*r0+a*a
    dlnR0 = 2*(2*r0-1)/D0-1j*k*S0/D0                                   # R = Delta^2 e^{-i k r*}
    dlnpsi0 = (D0/S0)*(dlnR0+(s/2)*(2*r0-1)/D0+r0/S0)                  # psi normalised to 1 at the start
    sol = solve_ivp(rhs, (xs0, xs1), [1.0+0j, dlnpsi0, d0], method="DOP853", rtol=rtol, atol=1e-300)
    if not (sol.success and abs(sol.t[-1]-xs1) < 1e-9): raise RuntimeError(str(sol.message))
    psi, dpsi, r = sol.y[0, -1], sol.y[1, -1], rp+sol.y[2, -1]
    D = r*r-r+a*a; S = r*r+a*a; F = D/S
    cols = []
    for eps in (-1, 1):
        p, cf = kt.teuk_series(om, a, m, s, lam, eps); u, du = kt.eval_series(p, cf, r)
        ph = np.exp(1j*eps*om*xs1)                                      # e^{eps om h} removed analytically
        Rv = ph*u; dRv = ph*(1j*eps*om*S/D*u+du)
        pv = D**(s/2)*np.sqrt(S)*Rv
        dpv = F*(D**(s/2)*np.sqrt(S)*dRv+Rv*((s/2)*D**(s/2-1)*(2*r-1)*np.sqrt(S)+D**(s/2)*r/np.sqrt(S)))
        cols.append((pv, dpv))
    Mat = np.array([[cols[0][0], cols[1][0]], [cols[0][1], cols[1][1]]])
    Yin, Yout = np.linalg.solve(Mat, np.array([psi, dpsi]))
    lnP = np.log(kt.TS_C2(om, a, m, lam))+2*np.log(abs(Yout/Yin))+4*eta-np.log(256)-8*np.log(om)
    return lnP, lam

def lnP_leading(om, j, l, m, s=-2, lam=None, closed_C2=False):
    """Leading-order analytic ln[e^{4 d om}(1-Gamma)].  closed_C2: use the leading asymptotic |C_TS|^2 instead of the exact one."""
    M = Mk; a = j*M; rp = M+np.sqrt(M*M-a*a); rm = M-np.sqrt(M*M-a*a); q = Q_INDEX[(l, m)]; v = q-m; kap = s/2-v/4
    ImFb = a*m/(rp-rm)*np.arccos(a/M)-(s/2)*np.log(2*M*a)+(s+v/2)*np.log(2*a)+kap*np.log(2*M)
    if closed_C2:
        c = a*om; lead = 16*(v*v-1)*(v*v-9)
        C2 = lead*c**4 if lead != 0 else 144*M*M*om*om
    else:
        if lam is None: lam = lam_sep(s, l, m, a*om)
        C2 = kt.TS_C2(om, a, m, lam)
    mult = 2**(1-4*kap)*np.pi*rgamma(0.5-2*kap)**2
    return np.log(C2)-np.log(256)-8*np.log(om)+np.log(mult)+4*ImFb-4*kap*np.log(2*om)

def balanced_eta(om, j, l, m, xs1, rho=1.0, s=-2, eta_min=7.5):
    """Depth parameter eta for which reflected/incident amplitudes at the match radius are in the ratio rho (from the
    leading-order law).  Needed for modes whose prefactor grows with omega (m < 0): at fixed eta the reflected wave
    swamps the incident one at the match point and Y_in is lost to roundoff."""
    a = j*Mk; v = Q_INDEX[(l, m)]-m; lead = 16*(v*v-1)*(v*v-9); c = a*om
    lnC2 = np.log(lead*c**4) if lead != 0 else np.log(144*Mk*Mk*om*om)
    lnratio = 0.5*(lnP_leading(om, j, l, m, closed_C2=True)-lnC2+np.log(256)+8*np.log(om))+4*np.log(xs1)
    return max(eta_min, 0.5*(lnratio-np.log(rho)))

def lnR22_closed(om, j):
    """Closed-form (2,2) law, ln(1-Gamma), units 2M = 1 (M omega = om/2)."""
    b = np.sqrt(1-j*j); Dj = 1.5*np.pi+j+np.arccos(j)/b; nu = om/2
    return np.log(9*np.pi/4096)-10*np.log(j)+4*j*np.arccos(j)/b-5*np.log(nu)-4*nu*Dj

if __name__ == "__main__":
    import time
    j = 0.99; d = kt.kerr_scales(j)[0]
    for om in (40.0, 85.0):
        t0 = time.time(); l1, lam = lnP_numeric(om, j, 2, 2, 7.5); l2, _ = lnP_numeric(om, j, 2, 2, 10.0, xs1=70.0)
        print(f"k={om}: lnR={l1-4*d*om:.5f} two-path diff={abs(l1-l2):.1e}  lead={lnR22_closed(om, j):.5f}  resid={l1-lnP_leading(om, j, 2, 2, closed_C2=True):.5f}"
              f"  closed-vs-general={lnR22_closed(om, j)+4*d*om-lnP_leading(om, j, 2, 2, closed_C2=True):.2e}  lam-lam_asym={lam-lam_asymptotic(-2, -1, 2, j*Mk*om):.2e}  [{time.time()-t0:.0f}s]")
