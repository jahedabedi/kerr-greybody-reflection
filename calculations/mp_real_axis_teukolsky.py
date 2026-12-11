#!/usr/bin/env python
"""Arbitrary-precision REAL-AXIS benchmark for the Kerr gravitational (Teukolsky s = -2) reflectivity 1 - Gamma_lm.

Self-contained: only mpmath (and the standard library) is used.  Nothing is imported from the project's
`simulations/` directory and no analytic continuation of r_* is made; the radial variable is the real
Boyer-Lindquist r > r_+ throughout.  Units G = c = M = 1 internally; the frequency argument is x = 2 M omega.

Equation (time dependence e^{-i w t + i m phi}):
    Delta R'' + (s+1) Delta' R' + [ (K^2 - 2 i s (r-M) K)/Delta + 4 i s w r - lam ] R = 0,
    K = (r^2+a^2) w - a m,  Delta = (r-r+)(r-r-),  lam = A_slm(a w) + (a w)^2 - 2 a m w.
Multiplying by Delta gives polynomial coefficients, so every local expansion obeys an exact finite recurrence:

 1. Angular constant A_slm(c = a w):
      (a) spectral matrix  diag[L(L+1) - s(s+1)] - c^2 cos^2 + 2 c s cos  in the spin-weighted spherical-harmonic
          basis (mpmath eigsy, two basis sizes), and
      (b) Leaver's angular three-term continued fraction (independent route), polished to the working precision.
    (b) is used in the radial problem; |(a) - (b)| is returned as a cross-check.
 2. Ingoing horizon solution: Frobenius series in t = r - r+ with exponent rho = -s - i K(r+)/(r+ - r-)
    (R ~ Delta^{-s} e^{-i k r_*}), convergence radius r+ - r-.
 3. Outward continuation on the real axis by Taylor expansions at ordinary points (radius of convergence r0 - r+),
    step h = min(theta (r0 - r+), phi / k_loc), k_loc = |K|/Delta (bounds the cancellation to ~phi/2.3 digits).
 4. At r = R_match the solution is decomposed, R_in = Y_in f_- + Y_out f_+, with the asymptotic series
       f_- = e^{-i w r_*} r^{-1} (1 + b1/r + ...),  f_+ = e^{+i w r_*} r^{3} (1 + ...),
       r_* = r + A ln(r - r+) - B ln(r - r-),  A = 2 M r+/(r+ - r-),  B = 2 M r-/(r+ - r-),
    summed until the terms fall below the working precision (R_match is chosen so that this happens before the
    optimal truncation point; the smallest relative term is returned as `asym_log10_err`).
       Y_out/Y_in = W[R_in, f_-] / W[f_+, R_in],   Y_in = W[f_+, R_in] / W[f_+, f_-].
 5. Reflectivity (Teukolsky & Press 1974):
       1 - Gamma = |C|^2 |Y_out|^2 / (256 w^8 |Y_in|^2),
       |C|^2 = [(lam+2)^2 + 4 a m w - 4 a^2 w^2][lam^2 + 36 a m w - 36 a^2 w^2]
               + (2 lam + 3)(96 a^2 w^2 - 48 a m w) + 144 w^2 (M^2 - a^2).
    Independent flux balance: the horizon flux gives
       Gamma_hor = (2 M r+)^5 k (k^2 + 4 eps^2)(k^2 + 16 eps^2) |Y_hole|^2 / (w^5 |Y_in|^2),
       k = w - m Omega_H, eps = sqrt(M^2 - a^2)/(4 M r+),  R -> Y_hole Delta^2 e^{-i k r_*},
    which does not contain |C|^2.  `ln_1mGamma_hor` = ln(1 - Gamma_hor) is returned as well; it must equal
    ln(1 - Gamma) (energy conservation) and tests the Teukolsky-Starobinsky normalisation at every node.

Precision: the reflected wave is ~ sqrt(1 - Gamma) relative to the incident one on the real axis, so the working
precision must exceed 0.217 |ln(1 - Gamma)| digits.  Default: dps = 60 + 0.45 * B(x), with the a-priori bound
B(x) = 13.5 x + 10 ln(x + 2) + 20 >= |ln(1 - Gamma)| (no project input).  `stability_scan` repeats a node with a
higher dps, a larger R_match and smaller steps.

Also provided: `rw_reflectivity` (Regge-Wheeler s = 2 real-axis computation with the same series machinery, a
different equation and no Teukolsky-Starobinsky constant) for the j -> 0 check.

Command line:
    python mp_real_axis_teukolsky.py --j 0.9 --l 2 --m 2 --x 10            # one node
    python mp_real_axis_teukolsky.py --j 0.9 --x 10 --scan                 # with dps / R / step variations
    python mp_real_axis_teukolsky.py --demo                                # threshold, Schwarzschild and tail demo
"""
import argparse
import math
import time
from mpmath import mp, mpf, mpc

# ----------------------------------------------------------------------------------------------------------------
# polynomial helpers (coefficient lists, lowest degree first)
# ----------------------------------------------------------------------------------------------------------------
def _padd(*ps):
    n = max(len(p) for p in ps); out = [mpf(0)]*n
    for p in ps:
        for i, c in enumerate(p): out[i] = out[i] + c
    return out

def _pmul(p, q):
    out = [mpf(0)]*(len(p)+len(q)-1)
    for i, a in enumerate(p):
        for k, b in enumerate(q): out[i+k] = out[i+k] + a*b
    return out

def _pscal(p, c): return [c*x for x in p]

def _pshift(p, r0):
    """Coefficients of p(r0 + t) in powers of t (repeated synthetic division)."""
    p = list(p); n = len(p); out = []
    for i in range(n):
        for k in range(n-2, i-1, -1): p[k] = p[k] + r0*p[k+1]
        out.append(p[i])
    return out

def _prescale(p, h, k):
    """Coefficients of p(h tau)/h^k in powers of tau."""
    return [c*h**(i-k) for i, c in enumerate(p)]

def _get(p, i): return p[i] if 0 <= i < len(p) else None

# ----------------------------------------------------------------------------------------------------------------
# local power series  u = tau^rho sum_n d_n tau^n  of  P2 u'' + P1 u' + P0 u = 0, evaluated at tau = 1
# ----------------------------------------------------------------------------------------------------------------
def _series_sum(P2, P1, P0, rho, d_init, emin, nmax=200000, guard=8, run=8):
    """Returns (u(1), du/dtau(1), n_terms, cancellation_digits).  A term d_n tau^(n+rho) contributes
    G_n(e) = P2[e+2] q (q-1) + P1[e+1] q + P0[e],  q = n + rho, to the coefficient of tau^(n+rho+e); the recurrence
    solves the coefficient of tau^(n+rho+emin) for d_n (emin = -2 at an ordinary point, 0 at a regular singular one)."""
    emax = max(len(P2)-3, len(P1)-2, len(P0)-1)
    d = list(d_init); n0 = len(d)
    qs = [k+rho for k in range(n0)]
    U = mp.fsum(d); dU = mp.fsum(q*x for q, x in zip(qs, d))
    big = max(mp.mag(x) for x in d if x != 0)
    thresh = -mp.prec-guard; small = 0
    a2, a1, a0 = _get(P2, emin+2), _get(P1, emin+1), _get(P0, emin)
    cols = [(_get(P2, e+2), _get(P1, e+1), _get(P0, e)) for e in range(emin+1, emax+1)]
    for n in range(n0, nmax):
        q = n+rho
        lead = 0
        if a2 is not None: lead = a2*q*(q-1)
        if a1 is not None: lead = lead+a1*q
        if a0 is not None: lead = lead+a0
        acc = 0
        for i, (c2, c1, c0) in enumerate(cols):
            k = n-1-i
            if k < 0: break
            dk = d[k]
            if dk == 0: continue
            qk = qs[k]; g = 0
            if c2 is not None: g = c2*(qk-1)
            if c1 is not None: g = g+c1
            g = g*qk
            if c0 is not None: g = g+c0
            acc = acc+dk*g
        dn = -acc/lead
        d.append(dn); qs.append(q); U = U+dn; dU = dU+q*dn
        if dn != 0:
            mg = mp.mag(dn)
            if mg > big: big = mg
            ref = max(mp.mag(U), mp.mag(dU)) if (U != 0 and dU != 0) else big
            small = small+1 if mg+mp.mag(n+1) < ref+thresh else 0
        else:
            small += 1
        if small >= run: break
    else:
        raise RuntimeError("local series did not converge")
    canc = (big-mp.mag(U))*math.log10(2) if U != 0 else 0.0
    return U, dU, len(d), max(canc, 0.0)

def _asym_series(Q2, Q1, Q0, p, r):
    """u = sum_n b_n r^(p-n) of Q2 u'' + Q1 u' + Q0 u = 0 (b_0 = 1).  Returns (u, du/dr, n_used, log10 of the
    smallest 8-term window maximum of |b_n r^-n| reached).  Terms are summed until 8 consecutive ones are below the
    working precision; if the series starts to diverge first (optimal truncation) the sum is cut at the smallest
    window and the returned error estimate is then larger than -dps."""
    emax = max(len(Q2)-3, len(Q1)-2, len(Q0)-1)
    def H(n, e):
        g = 0; q = p-n
        c2, c1, c0 = _get(Q2, e+2), _get(Q1, e+1), _get(Q0, e)
        if c2 is not None: g = c2*q*(q-1)
        if c1 is not None: g = g+c1*q
        if c0 is not None: g = g+c0
        return g
    h0 = H(0, emax)
    scale = max(abs(x) for x in list(Q1)+list(Q0))
    assert abs(h0) <= scale*mpf(10)**(-mp.dps+8), ("indicial condition at infinity violated", h0)
    rinv = [mpf(1)/r**k for k in range(emax+4)]
    t = [mpc(1)]; mags = [1]
    thresh = -mp.prec-8; floor_ = thresh-200; W = 8
    best_w = None; best_N = 0; N = 1; converged = False
    while True:
        acc = 0
        for jj in range(1, emax+3):
            k = N-jj
            if k < 0: break
            acc = acc+t[k]*rinv[jj]*H(k, emax-jj)
        tN = -acc/H(N, emax)
        t.append(tN); mags.append(mp.mag(tN) if tN != 0 else floor_)
        if N >= W:
            # window maximum: single accidentally small (or exactly vanishing) terms must not stop the sum
            wmax = max(mags[N-W+1:N+1])
            if best_w is None or wmax < best_w: best_w = wmax; best_N = N
            if wmax < thresh: converged = True; break
            if wmax > best_w+12: break                # terms grow again: optimal truncation at best_N
        N += 1
        if N > 400000: raise RuntimeError("asymptotic series: too many terms")
    nuse = N if converged else best_N-W+1
    S = mp.fsum(t[:nuse+1]); dS = mp.fsum((p-n)*t[n] for n in range(nuse+1))
    rp_ = r**p
    return rp_*S, rp_*dS/r, nuse, best_w*math.log10(2)

# ----------------------------------------------------------------------------------------------------------------
# angular separation constant
# ----------------------------------------------------------------------------------------------------------------
def angular_spectral(s, l, m, c, N=None, dps=34):
    """A_slm(c) from the spectral matrix in the spin-weighted spherical-harmonic basis (mpmath eigsy)."""
    with mp.workdps(dps):
        c = mpf(c); lmin = max(abs(s), abs(m))
        if N is None: N = int(40+2.2*abs(float(c))+10*math.sqrt(abs(float(c))))
        dg = []; off = []
        for i in range(N+2):
            L = lmin+i
            dg.append(mpf(-s*m)/(L*(L+1)) if L > 0 else mpf(0))
            L1 = L+1
            off.append(mp.sqrt(mpf((L1*L1-m*m)*(L1*L1-s*s))/((2*L1-1)*(2*L1+1)))/L1)
        Hm = mp.zeros(N, N)
        def Cel(i, k):
            if i == k: return dg[i]
            if abs(i-k) == 1: return off[min(i, k)]
            return mpf(0)
        for i in range(N):
            for k in range(max(0, i-2), min(N, i+3)):
                c2 = mp.fsum(Cel(i, q)*Cel(q, k) for q in range(max(0, i-1, k-1), min(N+2, i+2, k+2)))
                v = -c*c*c2+2*c*s*Cel(i, k)
                if i == k: v += (lmin+i)*(lmin+i+1)-s*(s+1)
                Hm[i, k] = v
        E = sorted(mp.eigsy(Hm, eigvals_only=True))
        return +E[l-lmin]

def _leaver_cf(s, l, m, c):
    """Leaver's angular continued-fraction function f(A, N) (inversion index l - lmin) for the ansatz
    S = e^{c u} (1+u)^{k1} (1-u)^{k2} sum_n a_n (1+u)^n,  u = cos(theta), k1 = |m-s|/2, k2 = |m+s|/2."""
    k1 = mpf(abs(m-s))/2; k2 = mpf(abs(m+s))/2; i0 = l-max(abs(s), abs(m))
    def al(n): return -2*(n+1)*(n+2*k1+1)
    def ga(n): return 2*c*(n+k1+k2+s)
    def cf(A, N):
        b0 = -(2*c*(2*k1+s+1)-(k1+k2)*(k1+k2+1))-(c*c+s*(s+1)+A); b1 = 2*(k1+k2+1-2*c)
        def be(n): return n*(n-1)+n*b1+b0
        t = mpf(0)
        for n in range(N, i0, -1): t = al(n-1)*ga(n)/(be(n)-t)
        v = mpf(0)
        for n in range(0, i0): v = al(n)*ga(n+1)/(be(n)-v)
        return be(i0)-v-t
    return cf

def angular_leaver(s, l, m, c, seed, dps=None):
    """A_slm(c) from Leaver's angular continued fraction, root polished from `seed` by secant iteration.
    The symmetry A_{s,l,m}(c) = A_{s,l,-m}(-c) (theta -> pi - theta) gives two equivalent continued fractions;
    the one with negative argument is used: it is well conditioned (df/dA ~ -1 at the root), whereas the other one
    loses more than 60 digits to cancellation at c ~ 40."""
    dps = dps or mp.dps
    if mpf(c) == 0: return mpf(l*(l+1)-s*(s+1))
    mm, sg = (-m, -1) if mpf(c) > 0 else (m, 1)       # continued fraction evaluated with argument -|c|
    with mp.workdps(dps+40):                         # guard digits: the tolerance below is 10^-(dps+6)
        cf = _leaver_cf(s, l, mm, sg*mpf(c))
        N = int(60+8*abs(float(c))+1.2*dps)
        while True:                                   # depth: converged to working precision at the seed
            f1, f2 = cf(mpf(seed), N), cf(mpf(seed), 2*N)
            if abs(f1-f2) <= mpf(10)**(-dps-25)*(1+abs(f2)): break
            N *= 2
        x0 = mpf(seed); x1 = x0+mpf(10)**(-12)*(1+abs(x0)); f0 = cf(x0, N); f1 = cf(x1, N)
        tol = mpf(10)**(-dps-6)
        for _ in range(60):                           # secant iteration
            if f1 == f0 or f1 == 0: break
            x2 = x1-f1*(x1-x0)/(f1-f0); x0, f0 = x1, f1; x1 = x2; f1 = cf(x1, N)
            if abs(x1-x0) <= tol*(1+abs(x1)): break
        else:
            raise RuntimeError("Leaver continued fraction: no convergence")
        return +x1

def angular_constant(s, l, m, c, dps=None):
    """Returns (A from Leaver CF at working precision, A from the spectral matrix, |difference|, spectral basis test)."""
    dps = dps or mp.dps
    cf_ = float(c)
    N1 = int(40+2.2*abs(cf_)+10*math.sqrt(abs(cf_)))
    A1 = angular_spectral(s, l, m, c, N=N1); A2 = angular_spectral(s, l, m, c, N=N1+16)
    A = angular_leaver(s, l, m, c, A2, dps)
    return A, A2, abs(A-A2), abs(A1-A2)

# ----------------------------------------------------------------------------------------------------------------
# radial problem
# ----------------------------------------------------------------------------------------------------------------
def default_dps(x):
    """60 + 0.45 * (a-priori upper bound on |ln(1 - Gamma)|)."""
    x = abs(float(x))
    return int(math.ceil(60+0.45*(13.5*x+10*math.log(x+2)+20)))

def default_R(x, dps):
    """Matching radius (units of M): 2 w R = 1.25 dps ln 10 + 60, at least 12 M.  (The smallest term of the
    asymptotic series is ~ e^{-2 w R} times a power of w R; the factor 1.25 keeps it below 10^-dps.)"""
    return max(12.0, (1.25*dps*math.log(10)+60)/max(abs(float(x)), 1e-3))

def teukolsky_reflectivity(j, x, l=2, m=2, dps=None, R=None, theta=0.4, phi=10.0, t0_frac=None, lam=None,
                           verbose=False):
    """Kerr s = -2 reflectivity at spin j = a/M and frequency x = 2 M omega (strings are parsed exactly as decimals).
    Returns a dict; the main entry is 'ln_1mGamma' (mpf)."""
    s = -2
    dps = int(dps or default_dps(x))
    t_start = time.time()
    with mp.workdps(dps):
        j = mpf(j); x = mpf(x); M = mpf(1); a = j*M; w = x/(2*M)
        sq = mp.sqrt(M*M-a*a); rp = M+sq; rm = M-sq; dl = rp-rm
        c = a*w
        ang = None
        if lam is None:
            A_, A_spec, dA, dbasis = angular_constant(s, l, m, c, dps)
            lam = A_+c*c-2*m*c
            ang = dict(A=A_, A_spectral=A_spec, A_leaver_minus_spectral=dA, A_spectral_basis_change=dbasis)
        else:
            lam = mpf(lam)
        I = mpc(0, 1)
        # polynomials in r
        Dl = [a*a, -2*M, mpf(1)]; dDl = [-2*M, mpf(2)]; Sg = [a*a, mpf(0), mpf(1)]; dSg = [mpf(0), mpf(2)]
        Kp = [a*a*w-a*m, mpf(0), w]; rmM = [-M, mpf(1)]
        V = _padd(_pmul(Kp, Kp), _pscal(_pmul(rmM, Kp), -2*I*s), _pmul(Dl, [-lam, 4*I*s*w]))   # K^2-2is(r-M)K+Delta(4iswr-lam)
        P2r = _pmul(Dl, Dl); P1r = _pscal(_pmul(Dl, dDl), s+1)
        Kplus = (rp*rp+a*a)*w-a*m
        rho = -s-I*Kplus/dl
        # ---- 2. Frobenius series at r+ in t = r - r+, evaluated at t0
        Kminus = abs((rm*rm+a*a)*w-a*m)
        if t0_frac is None:
            t0_frac = min(0.4, phi/float(abs(Kplus)+Kminus+w*dl+1))
        t0 = dl*mpf(t0_frac)
        F2 = _pmul([mpf(0), mpf(0), mpf(1)], _pmul([dl, mpf(1)], [dl, mpf(1)]))         # t^2 (t+dl)^2
        F1 = _pscal(_pmul([mpf(0), mpf(1)], _pmul([dl, mpf(1)], [dl, mpf(2)])), s+1)    # (s+1) t (t+dl)(2t+dl)
        F0 = _pshift(V, rp)
        assert abs(rho*(rho-1)*dl*dl+(s+1)*dl*dl*rho+F0[0]) < mpf(10)**(-dps+10)*(1+abs(F0[0])), "indicial equation"
        U, dU, nfro, canc_fro = _series_sum(_prescale(F2, t0, 2), _prescale(F1, t0, 1), _prescale(F0, t0, 0), rho,
                                            [mpc(1)], 0)
        pref = mp.exp(rho*mp.log(t0))                 # R = t^rho (1 + ...): Y_hole = dl^-2 (times a phase)
        Rv = pref*U; dRv = pref*dU/t0
        r = rp+t0
        # ---- 3. Taylor continuation along the real axis
        Rm = mpf(R if R is not None else default_R(x, dps))
        nsteps = 0; canc_max = canc_fro; nterm_max = nfro
        while r < Rm:
            Dr = (r-rp)*(r-rm); kloc = abs((r*r+a*a)*w-a*m)/Dr
            h = min(mpf(theta)*(r-rp), mpf(phi)/kloc if kloc > 0 else Rm, Rm-r)
            if h < Rm-r: h = mpf(float(h))            # short mantissa; the last step lands exactly on R
            T2 = _prescale(_pshift(P2r, r), h, 2); T1 = _prescale(_pshift(P1r, r), h, 1); T0 = _prescale(_pshift(V, r), h, 0)
            U, dU, nt, cc = _series_sum(T2, T1, T0, 0, [Rv, h*dRv], -2)
            Rv, dRv = U, dU/h; r = r+h; nsteps += 1
            canc_max = max(canc_max, cc); nterm_max = max(nterm_max, nt)
        r = Rm
        # ---- 4. asymptotic series and Wronskians
        Aco = 2*M*rp/dl; Bco = 2*M*rm/dl
        rstar = r+Aco*mp.log(r-rp)-(Bco*mp.log(r-rm) if rm != 0 else 0)
        Dr = (r-rp)*(r-rm); Sr = r*r+a*a
        fs = {}
        for eps in (-1, 1):
            iw = I*eps*w
            Q1 = _padd(_pscal(_pmul(Sg, Dl), 2*iw), P1r)
            Q0 = _padd(_pscal(_padd(_pmul(dSg, Dl), _pscal(_pmul(Sg, dDl), -1)), iw),      # i eps w (S' Delta - S Delta')
                       _pscal(_pmul(dDl, Sg), (s+1)*iw),                                    # (s+1) i eps w Delta' S
                       _padd(_pscal(Sg, -2*a*m*w), [a*a*m*m]),                              # K^2 - w^2 S^2
                       _pscal(_pmul(rmM, Kp), -2*I*s), _pmul(Dl, [-lam, 4*I*s*w]))
            assert len(Q0) == 4          # the r^4 terms (K^2 - w^2 S^2) are cancelled analytically
            p = -2*s-1 if eps > 0 else -1
            u, du, nas, lg = _asym_series(P2r, Q1, Q0, p, r)
            ph = mp.exp(iw*rstar)
            fs[eps] = (ph*u, ph*(du+iw*Sr/Dr*u), nas, lg)
        fm, dfm = fs[-1][:2]; fp, dfp = fs[1][:2]
        W_Rm = Rv*dfm-dRv*fm; W_pR = fp*dRv-dfp*Rv; W_pm = fp*dfm-dfp*fm
        ratio = W_Rm/W_pR; Yin = W_pR/W_pm; Yout = W_Rm/W_pm
        # ---- 5. fluxes
        aw = a*w
        C2 = ((lam+2)**2+4*aw*m-4*aw*aw)*(lam**2+36*aw*m-36*aw*aw)+(2*lam+3)*(96*aw*aw-48*aw*m)+144*w*w*(M*M-a*a)
        ln_refl = mp.log(C2)-mp.log(256)-8*mp.log(w)+2*mp.log(abs(ratio))
        OmH = a/(2*M*rp); k = w-m*OmH; eh = sq/(4*M*rp)
        Yhole2 = dl**(-4)
        Gam_hor = (2*M*rp)**5*k*(k*k+4*eh*eh)*(k*k+16*eh*eh)*Yhole2/(w**5*abs(Yin)**2)
        one_m = 1-Gam_hor
        ln_hor = mp.log(one_m) if one_m > 0 else mp.nan
        out = dict(j=j, x=x, l=l, m=m, dps=dps, R=Rm, theta=theta, phi=phi, t0_frac=float(t0_frac),
                   ln_1mGamma=+ln_refl, ln_1mGamma_hor=ln_hor, Gamma_hor=+Gam_hor, lam=+lam, C2=+C2,
                   ln_abs_Yout_over_Yin=mp.log(abs(ratio)), k_horizon=+k, Omega_H=+OmH,
                   nsteps=nsteps, nterm_max=nterm_max, cancellation_digits=canc_max,
                   asym_log10_err=max(fs[-1][3], fs[1][3]), asym_terms=(fs[-1][2], fs[1][2]),
                   seconds=time.time()-t_start)
        if ang: out.update(ang)
        if verbose:
            print(f"  [dps={dps} R={float(Rm):.2f} steps={nsteps} maxterms={nterm_max} canc={canc_max:.1f} dig "
                  f"asym=1e{out['asym_log10_err']:.0f} {out['seconds']:.1f}s]")
        return out

def stability_scan(j, x, l=2, m=2, dps=None, verbose=False):
    """Base run plus three variations (higher dps; larger R_match; smaller steps and Frobenius radius).
    Returns (base result, max |change| of ln(1-Gamma) as float, list of (label, ln) entries)."""
    dps = int(dps or default_dps(x))
    base = teukolsky_reflectivity(j, x, l, m, dps=dps, verbose=verbose)
    lam = None
    R0 = float(base["R"])
    dps2 = dps+max(30, int(0.25*dps))
    runs = [("dps+", dict(dps=dps2, R=R0)),                 # same radius, more digits (asymptotic sums then use optimal truncation only if needed)
            ("R*1.4", dict(dps=dps, R=1.4*R0)),
            ("steps", dict(dps=dps, R=R0, theta=0.25, phi=5.0, t0_frac=0.5*base["t0_frac"]))]
    vals = [("base", base["ln_1mGamma"])]; dmax = 0.0
    for lab, kw in runs:
        o = teukolsky_reflectivity(j, x, l, m, verbose=verbose, **kw)
        with mp.workdps(max(dps, dps2)):
            dmax = max(dmax, float(abs(o["ln_1mGamma"]-base["ln_1mGamma"])))
        vals.append((lab, o["ln_1mGamma"]))
    return base, dmax, vals

# ----------------------------------------------------------------------------------------------------------------
# Regge-Wheeler (Schwarzschild, axial, spin 2) real-axis reflectivity - separate equation for the j -> 0 check
# ----------------------------------------------------------------------------------------------------------------
def rw_reflectivity(x, l=2, dps=None, R=None, theta=0.4, phi=10.0):
    """ln(1 - Gamma) = ln|A_out/A_in|^2 for psi'' + (w^2 - V) psi = 0 in r_*, V = (1-2M/r)(l(l+1)/r^2 - 6M/r^3),
    written as  r^2 (r-2)^2 psi'' + 2 r (r-2) psi' + [w^2 r^4 - (r-2)(l(l+1) r - 6)] psi = 0  (M = 1)."""
    dps = int(dps or default_dps(x))
    with mp.workdps(dps):
        x = mpf(x); w = x/2; I = mpc(0, 1); L = l*(l+1)
        P2 = _pmul([mpf(0), mpf(0), mpf(1)], _pmul([mpf(-2), mpf(1)], [mpf(-2), mpf(1)]))
        P1 = _pscal(_pmul([mpf(0), mpf(1)], [mpf(-2), mpf(1)]), 2)
        P0 = _padd([mpf(0), mpf(0), mpf(0), mpf(0), w*w], _pscal(_pmul([mpf(-2), mpf(1)], [mpf(-6), mpf(L)]), -1))
        rho = -2*I*w
        t0f = min(0.4, phi/float(4*w+1)); t0 = 2*mpf(t0f)
        F2 = _pmul([mpf(0), mpf(0), mpf(1)], _pmul([mpf(2), mpf(1)], [mpf(2), mpf(1)]))
        F1 = _pscal(_pmul([mpf(0), mpf(1)], [mpf(2), mpf(1)]), 2)
        F0 = _pshift(P0, mpf(2))
        U, dU, _, _ = _series_sum(_prescale(F2, t0, 2), _prescale(F1, t0, 1), _prescale(F0, t0, 0), rho, [mpc(1)], 0)
        pref = mp.exp(rho*mp.log(t0)); psi = pref*U; dpsi = pref*dU/t0; r = 2+t0
        Rm = mpf(R if R is not None else default_R(x, dps))
        while r < Rm:
            kloc = w*r/(r-2)
            h = min(mpf(theta)*(r-2), mpf(phi)/kloc, Rm-r)
            if h < Rm-r: h = mpf(float(h))
            U, dU, _, _ = _series_sum(_prescale(_pshift(P2, r), h, 2), _prescale(_pshift(P1, r), h, 1),
                                      _prescale(_pshift(P0, r), h, 0), 0, [psi, h*dpsi], -2)
            psi, dpsi = U, dU/h; r = r+h
        r = Rm; rstar = r+2*mp.log(r-2); g = r/(r-2); fs = {}
        for eps in (-1, 1):
            iw = I*eps*w
            u, du, _, lg = _asym_series([mpf(0), mpf(0), mpf(-2), mpf(1)], [mpf(0), mpf(2), mpf(0), 2*iw],
                                        [mpf(6), mpf(-L)], 0, r)
            ph = mp.exp(iw*rstar); fs[eps] = (ph*u, ph*(du+iw*g*u), lg)
        fm, dfm = fs[-1][:2]; fp, dfp = fs[1][:2]
        ratio = (psi*dfm-dpsi*fm)/(fp*dpsi-dfp*psi)
        return dict(x=x, l=l, dps=dps, ln_1mGamma=2*mp.log(abs(ratio)), asym_log10_err=max(fs[-1][2], fs[1][2]))

# ----------------------------------------------------------------------------------------------------------------
def _demo():
    print("Demo 1: superradiant threshold w = m Omega_H, (2,2), j = 0.9: 1 - Gamma must be 1")
    with mp.workdps(60):
        jj = mpf("0.9"); rp = 1+mp.sqrt(1-jj*jj); xth = 2*2*jj/(2*rp)
    o = teukolsky_reflectivity("0.9", xth, 2, 2, dps=60)
    print("   ln(1-Gamma) =", mp.nstr(o["ln_1mGamma"], 5), "  Gamma_hor =", mp.nstr(o["Gamma_hor"], 5))
    print("Demo 2: Schwarzschild limit at 2Mw = 2: Teukolsky j = 0 against Regge-Wheeler")
    o = teukolsky_reflectivity("0", "2", 2, 2); rw = rw_reflectivity("2", 2)
    print("   Teukolsky:", mp.nstr(o["ln_1mGamma"], 30)); print("   RW       :", mp.nstr(rw["ln_1mGamma"], 30))
    print("Demo 3: tail node (2,2), j = 0.9, 2Mw = 10 with stability scan")
    b, dmax, vals = stability_scan("0.9", "10", 2, 2, verbose=True)
    for lab, v in vals: print(f"   {lab:6s} ln(1-Gamma) = {mp.nstr(v, 40)}")
    print("   flux balance ln(1-Gamma_hor) - ln(1-Gamma) =", mp.nstr(b["ln_1mGamma_hor"]-b["ln_1mGamma"], 5))
    print(f"   max |change| = {dmax:.2e}")

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Arbitrary-precision real-axis Kerr s=-2 reflectivity ln(1-Gamma_lm).")
    ap.add_argument("--j", default="0.9"); ap.add_argument("--x", default="10", help="2 M omega")
    ap.add_argument("--l", type=int, default=2); ap.add_argument("--m", type=int, default=2)
    ap.add_argument("--dps", type=int, default=None); ap.add_argument("--R", type=float, default=None)
    ap.add_argument("--scan", action="store_true", help="repeat with other dps / R / step sizes")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.demo:
        _demo()
    elif a.scan:
        b, dmax, vals = stability_scan(a.j, a.x, a.l, a.m, dps=a.dps, verbose=True)
        for lab, v in vals: print(f"{lab:6s} ln(1-Gamma) = {mp.nstr(v, 40)}")
        print(f"max |change| = {dmax:.2e};  flux balance = {mp.nstr(b['ln_1mGamma_hor']-b['ln_1mGamma'], 5)}")
    else:
        o = teukolsky_reflectivity(a.j, a.x, a.l, a.m, dps=a.dps, R=a.R, verbose=True)
        print(f"j={a.j} ({a.l},{a.m}) 2Mw={a.x}: ln(1-Gamma) = {mp.nstr(o['ln_1mGamma'], 40)}")
        print(f"  from horizon flux: ln(1-Gamma_hor) = {mp.nstr(o['ln_1mGamma_hor'], 40)}")
        print(f"  A_slm = {mp.nstr(o['A'], 30)}  |Leaver - spectral| = {mp.nstr(o['A_leaver_minus_spectral'], 3)}")
