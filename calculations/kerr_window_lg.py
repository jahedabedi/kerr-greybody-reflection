"""Independent Kerr far-tail solver (v9): window integration around the branch point with Liouville-Green matching.

The radial equation psi'' + Q psi = 0 (psi = Delta^{s/2} (r^2+a^2)^{1/2} R, ' = d/dr_*) is integrated only on
r_* = r_*b + (t + i eta)/omega, |t| <= T (r_*b = image of r = -ia on the exterior sheet).  At both ends the solution is
matched to second-order Liouville-Green functions
    w_-/+ = (omega/p)^{1/2} exp(-/+ i P),   p^2 = Q + (3/4)(p0'/p0)^2 - p0''/(2 p0),  p0 = sqrt(Q),
whose phase P = omega r_* + F + int_infty^{r_*} (p - omega - F') is normalised at infinity (F = first-order phase,
F - i s ln r -> 0), so that w_-/+ are the unit-normalised physical solutions e^{-/+ i omega r_*} r^{+/- s}(1 + ...).
The transmitted solution at the left end is the Liouville-Green wave w_- (its normalisation cancels).  Then
    e^{4 d omega}(1 - Gamma) = |C_TS|^2 |B/A|^2 / (256 omega^8),      psi = A w_- + B w_+ at the right end,
with the factor e^{-2 i omega r_*b} removed analytically.  No Frobenius start, no asymptotic series in 1/r and no long
oscillatory integration are used, so the boundary treatment is independent of kerr_teukolsky_contour.py / kerr_far_tail.py;
the radial equation, angular eigenvalue and flux normalisation are shared.  Errors: the Liouville-Green basis differs from exact waves by
O(E/Q) (E = second-order residual), which matters only relative to the smaller of the two wave amplitudes at the match
point; lnP_window_balanced therefore chooses eta so that the two are comparable (checked by varying T and eta).  Units 2M = 1.
"""
import sys
from pathlib import Path
import numpy as np, sympy as sp
from scipy.integrate import solve_ivp
sys.path.insert(0, str(Path(__file__).resolve().parent))
import kerr_teukolsky_contour as kt, kerr_far_tail as kf
Mk = kt.Mk

def _build():
    r, om, a, m, lam, s = sp.symbols("r om a m lam s")
    D = r*r-r+a*a; S = r*r+a*a; K = S*om-a*m; G = s*(r-Mk)/S+r*D/S**2; f = D/S
    Q = (K*K-2*sp.I*s*(r-Mk)*K+D*(4*sp.I*s*om*r-lam))/S**2-G*G-f*sp.diff(G, r)
    Qr = sp.diff(Q, r); Qrr = sp.diff(Qr, r); fr = sp.diff(f, r)
    return sp.lambdify((r, om, a, m, lam, s), [Q, Qr, Qrr, f, fr], "numpy")
_QF = _build()

class Mode:
    def __init__(self, om, j, l, m, s=-2, order=2):
        self.om, self.j, self.l, self.m, self.s, self.order = om, j, l, m, s, order
        self.a = j*Mk; self.rp = Mk+np.sqrt(Mk**2-self.a**2); self.rm = Mk-np.sqrt(Mk**2-self.a**2)
        self.A = (self.rp**2+self.a**2)/(self.rp-self.rm); self.B = (self.rm**2+self.a**2)/(self.rp-self.rm)
        self.lam = kf.lam_sep(s, l, m, self.a*om); self.v = kf.Q_INDEX[(l, m)]-m; self.d = kt.kerr_scales(j)[0]
        # image of r = -ia on the exterior sheet (principal logs are the exterior continuation in Im r < 0)
        rb = -1j*self.a; self.xb = self.X(rb)
        assert abs(self.xb.imag+self.d) < 1e-12, (self.xb, self.d)
    def X(self, r): return r+self.A*np.log(r-self.rp)-self.B*np.log(r-self.rm)
    def Qall(self, r): return _QF(r, self.om, self.a, self.m, self.lam, self.s)
    def p0E(self, r):
        Q, Qr, Qrr, f, fr = self.Qall(r); p0 = self.om*np.sqrt(Q/self.om**2)
        p0x = f*Qr/(2*p0); p0xx = f*((fr*Qr+f*Qrr)/(2*p0)-f*Qr*Qr/(4*p0**3))
        return Q, p0, 0.75*(p0x/p0)**2-p0xx/(2*p0), f, Qr
    def p(self, r):
        """p (order-2 Liouville-Green momentum) and p'/p (x-derivative)."""
        Q, p0, E, f, Qr = self.p0E(r)
        if self.order == 1: return p0, f*Qr/(2*p0*p0), Q
        p2 = self.om*np.sqrt((Q+E)/self.om**2); h = 1e-4*max(1.0, abs(r))*1e-1
        Er = (self.p0E(r+h)[2]-self.p0E(r-h)[2])/(2*h)
        return p2, f*(Qr+Er)/(2*p2*p2), Q+E
    def F(self, r):
        a, m, s, v = self.a, self.m, self.s, self.v
        return (-(a*m/(self.rp-self.rm))*(np.log(r-self.rp)-np.log(r-self.rm))-0.5j*s*(np.log(r-self.rp)+np.log(r-self.rm))
                + 1j*(s+v/2)*np.log(r-1j*a)+1j*(s-v/2)*np.log(r+1j*a))
    def Fr(self, r):
        a, m, s, v = self.a, self.m, self.s, self.v; D = r*r-r+a*a; S = r*r+a*a
        return -(a*m+1j*s*(r-Mk))/D+(2j*s*r-a*v)/S

def lnP_window(om, j, l, m, eta=10.0, T=300.0, Xfar=300.0, order=2, s=-2, rtol=1e-12, return_parts=False):
    if s != -2: raise ValueError("this routine implements the s = -2 horizon condition R ~ Delta^2 e^(-i k r_*) and the s = -2 flux conversion; other spin weights are not supported")
    md = Mode(om, j, l, m, s, order); w = md.om
    # (1) exterior-sheet radius at the far right point of the contour (Newton from r ~ x)
    xfar = md.xb.real+Xfar+1j*(md.xb.imag+eta/w); r = xfar-md.A*np.log(xfar)+md.B*np.log(xfar)
    for _ in range(100):
        Fv = md.X(r)-xfar; r -= Fv*((r-md.rp)*(r-md.rm))/(r*r+md.a**2)
        if abs(Fv) < 1e-14: break
    assert abs(md.X(r)-xfar) < 1e-11 and r.real > 10
    rfar = r
    # (2) tail of the phase integral beyond x_far:  I = int_{rfar}^{inf} [(p-w) S/Delta - F_r] dr   (Gauss-Legendre in 1/r)
    xg, wg = np.polynomial.legendre.leggauss(80); sg = 0.5*(xg+1); wg = 0.5*wg
    def integrand(rr):
        pp, _, Q2 = md.p(rr); return (Q2-w*w)/(pp+w)*(rr*rr+md.a**2)/((rr-md.rp)*(rr-md.rm))-md.Fr(rr)
    Itail = sum(wg[i]*integrand(rfar/(1-sg[i]))*rfar/(1-sg[i])**2 for i in range(len(sg)))
    # (3) r along the contour from x_far to t = +T, with J = int (p - w) dx
    def rhsJ(x, y):
        rr = y[0]+1j*y[1]; pp, _, Q2 = md.p(rr); fr_ = ((rr-md.rp)*(rr-md.rm))/(rr*rr+md.a**2); g = (Q2-w*w)/(pp+w)
        return [fr_.real, fr_.imag, g.real, g.imag]
    xT = md.xb.real+T/w
    sJ = solve_ivp(rhsJ, [xfar.real, xT], [rfar.real, rfar.imag, 0.0, 0.0], method="DOP853", rtol=1e-12, atol=1e-14)
    if not (sJ.success and abs(sJ.t[-1]-xT) < 1e-9): raise RuntimeError(f"ODE integration failed/partial: {sJ.message} (reached {sJ.t[-1]})")
    rT = sJ.y[0, -1]+1j*sJ.y[1, -1]; J = -(sJ.y[2, -1]+1j*sJ.y[3, -1])            # J = int_{xT}^{xfar}(p-w) dx
    Ptil = (T+1j*eta)+md.F(rfar)-Itail-J                                           # P - w*x_b at the right end
    # (4) continue r along the contour to t = -T
    sr = solve_ivp(lambda x, y: [(((y[0]+1j*y[1])-md.rp)*((y[0]+1j*y[1])-md.rm)/((y[0]+1j*y[1])**2+md.a**2)).real,
                                 (((y[0]+1j*y[1])-md.rp)*((y[0]+1j*y[1])-md.rm)/((y[0]+1j*y[1])**2+md.a**2)).imag],
                   [xT, md.xb.real-T/w], [rT.real, rT.imag], method="DOP853", rtol=1e-13, atol=1e-15, max_step=0.05/w*5)
    if not (sr.success and abs(sr.t[-1]-(md.xb.real-T/w)) < 1e-9): raise RuntimeError(f"ODE integration failed/partial: {sr.message} (reached {sr.t[-1]})")
    rL = sr.y[0, -1]+1j*sr.y[1, -1]
    assert abs(md.X(rL)-(md.xb+(-T+1j*eta)/w)) < 1e-8*max(1, T/w), "left point left the exterior sheet"
    # (5) psi from t = -T (transmitted Liouville-Green wave) to t = +T
    pL, dlnpL, _ = md.p(rL); y0 = 1.0+0j; dy0 = (-1j*pL-0.5*dlnpL)/w                # d/dt = (1/w) d/dx
    def rhs(t, Y):
        rr = Y[0]+1j*Y[1]; y = Y[2]+1j*Y[3]; dy = Y[4]+1j*Y[5]
        fr_ = ((rr-md.rp)*(rr-md.rm))/(rr*rr+md.a**2)/w; Q = md.Qall(rr)[0]; ddy = -Q/(w*w)*y
        return [fr_.real, fr_.imag, dy.real, dy.imag, ddy.real, ddy.imag]
    sv = solve_ivp(rhs, [-T, T], [rL.real, rL.imag, y0.real, y0.imag, dy0.real, dy0.imag], method="DOP853", rtol=rtol, atol=1e-14, max_step=0.05)
    if not (sv.success and abs(sv.t[-1]-T) < 1e-9): raise RuntimeError(f"ODE integration failed/partial: {sv.message} (reached {sv.t[-1]})")
    rR = sv.y[0, -1]+1j*sv.y[1, -1]; y = sv.y[2, -1]+1j*sv.y[3, -1]; dy = sv.y[4, -1]+1j*sv.y[5, -1]
    assert abs(rR-rT) < 1e-7*abs(rT), ("r(T) mismatch", rR, rT)
    pR, dlnpR, _ = md.p(rT); amp = np.sqrt(w/pR)
    wm, wp = amp*np.exp(-1j*Ptil), amp*np.exp(1j*Ptil)
    dwm, dwp = (-1j*pR-0.5*dlnpR)/w*wm, (1j*pR-0.5*dlnpR)/w*wp
    det = wm*dwp-wp*dwm; Acoef = (y*dwp-wp*dy)/det; Bcoef = (wm*dy-y*dwm)/det
    lnP = np.log(kt.TS_C2(w, md.a, m, md.lam))+2*np.log(abs(Bcoef/Acoef))-np.log(256)-8*np.log(w)
    if return_parts: return lnP, dict(ratio_at_T=abs(Bcoef*wp/(Acoef*wm)), lam=md.lam)
    return lnP

def lnP_window_balanced(om, j, l, m, T=300.0, shift=0.0, eta0=8.0, **kw):
    """Window solver at the depth where reflected and incident waves are comparable at the right match point
    (|B w_+| = |A w_-| e^{-2 shift}); there the O(E/Q) mismatch of the Liouville-Green basis cannot contaminate the
    smaller coefficient.  Returns (lnP, eta_used)."""
    _, parts = lnP_window(om, j, l, m, eta0, T, return_parts=True, **kw)
    eta = float(np.clip(eta0+0.5*np.log(parts["ratio_at_T"])+shift, 2.5, 40.0))
    return lnP_window(om, j, l, m, eta, T, **kw), eta

if __name__ == "__main__":
    import time
    for (j, l, m, om) in [(0.99, 2, 2, 85.0), (0.9, 2, 2, 40.0), (0.9, 2, -2, 85.0), (0.9, 2, 0, 170.0)]:
        t0 = time.time()
        ref = kf.lnP_numeric(om, j, l, m, 7.5 if m >= 0 else kf.balanced_eta(om, j, l, m, 55.0))[0]
        v = [lnP_window_balanced(om, j, l, m, T, sh, order=o) for (T, sh, o) in [(300, 0.0, 2), (450, 1.5, 2), (300, 0.0, 1)]]
        print(f"j={j} ({l},{m}) k={om}: series solver {ref:.8f} | window LG2 T=300 {v[0][0]:.8f} (eta={v[0][1]:.1f}), T=450 {v[1][0]:.8f} (eta={v[1][1]:.1f}) | LG1 {v[2][0]:.8f}   [{time.time()-t0:.0f}s]")
