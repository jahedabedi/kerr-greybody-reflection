"""Instrumented from the November 27 independent solver to return complex Cauchy data.

Independent Kerr s=-2 scattering test in M=1 units.

Run with Python, NumPy, SciPy and pybhpt. With no arguments test the seven
near-extremal nodes. --audit-grid prints the full review grid. With three numbers, test a single (j, x=2M omega, m=l).
No Letter code, tabulated flux, predicted power, or decay rate enters the ODE.
"""
import sys
from cmath import log
from math import sqrt
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eigvalsh
from pybhpt.swsh import spectral_sparse_matrix


def reflectivity(j, x, m, refined=False, match_point=None, return_data=False):
    s, w = -2, x/2
    sigma = sqrt((1-j)*(1+j))
    rp, rm = 1+sigma, 1-sigma
    # Recessive waves are continued in complex r. The matching point can move.
    tip = -1j*j + (0.035 if refined else 0)
    if match_point is not None:
        tip = match_point
    size, order, tol = (28., 26, 7e-13) if refined else (20., 18, 6e-12)
    basis = int(36+(8 if refined else 6)*sqrt(j*w))
    matrix = spectral_sparse_matrix(s, m, j*w, basis).toarray()
    lam = eigvalsh(matrix, subset_by_index=[0, 0])[0]
    # Writing R = prefactor * g gives D g'' + P g' + Q g = 0.
    # Minus prefactor: D**(-s) exp(-i integral K/D). Plus: exp(+i integral K/D).
    def coeff(sign):
        t = 1 + sign*s
        return (2j*sign*w, 2*t, -2*t+2j*sign*(j*j*w-j*m),
                1j*(4*s+2*sign)*w, -lam-(2*s if sign == -1 else 0))

    def walk(state, path, sign, power):
        p2, p1, p0, q1, q0 = coeff(sign)
        for left, right in zip(path, path[1:]):
            step = right-left
            def ode(t, state):
                r = left+t*step
                d = (r-rp)*(r-rm)
                p = (p2*r+p1)*r+p0
                q = q1*r+q0
                v, dv = state  # g = r**power v
                return (step*dv, -step*((p/d+2*power/r)*dv +
                             (q/d+power*(power-1)/r**2+power*p/(r*d))*v))
            sol = solve_ivp(ode, (0., 1.), state, method="DOP853",
                            rtol=tol, atol=tol*1e-3)
            if not sol.success:
                raise ArithmeticError(sol.message)
            state = sol.y[:, -1]
        r = path[-1]
        return r**power*state[0], r**power*(state[1]+power*state[0]/r)

    def jost(sign, path):
        p2, p1, p0, _, q0 = coeff(sign)
        power = 2*s-1 if sign == -1 else -2*s-1
        r = path[0]
        terms = [1.+0j]
        for n in range(1, order+1):
            k = power-n+1
            rhs = (k*(k-1)+p1*k+q0)*terms[-1]/r
            if n >= 2:
                k += 1
                rhs += (-2*k*(k-1)+p0*k)*terms[-2]/r**2
            if n >= 3:
                k += 1
                rhs += j*j*k*(k-1)*terms[-3]/r**3
            terms.append(rhs/(n*p2))
        state = [sum(terms), -sum(n*t for n,t in enumerate(terms))/r]
        return walk(state, path, sign, power)

    inc, dinc = jost(-1, [-1j*size, tip])
    edge = 5.4 if refined else 5.
    out, dout = jost(1, [edge+1j*size, edge-1j*j, tip])
    p2,p1,p0,q1,q0 = coeff(-1)
    # Regular ingoing Frobenius series after stripping the horizon phase.
    d1 = rp-rm
    pc = (p2*rp+p1)*rp+p0
    # The stripped horizon solution is analytic across rp. Continue below
    # the outer horizon on the exterior sheet, then approach the common match.
    interior = 1+(0.10 if refined else -0.05)*sigma-1e-8j*d1
    z = (interior-rp)*0.003
    terms = [1.+0j]
    for n in range(1,13):
        k = n-1
        rhs = (k*(k-1)+(2*p2*rp+p1)*k+q1*rp+q0)*terms[-1]*z
        if n >= 2:
            rhs += (p2*(k-1)+q1)*terms[-2]*z*z
        terms.append(-rhs/(n*(d1*(n-1)+pc)))
    h, dh = walk([sum(terms),sum(n*t for n,t in enumerate(terms))/z],
                 [rp+z, interior, tip], -1, 0)

    r = tip
    d = (r-rp)*(r-rm)
    k = (r*r+j*j)*w-j*m
    lp, lm = log(r-rp), log(r-rm)
    phase = w*(r+(rp*lp-rm*lm)/sigma) - j*m*(lp-lm)/(2*sigma)
    db = (-s*(2*r-2)-2j*k)/d
    wratio = (h*dinc-dh*inc)/(out*(dh+db*h)-dout*h)
    log_amp = -s*log(d).real+2*phase.imag+np.log(abs(wratio))
    c = j*w
    st = (((lam+2)**2+4*c*(m-c))*(lam**2+36*c*(m-c)) +
          (2*lam+3)*48*c*(2*c-m)+144*w*w*(1-j*j))
    if st <= 0:
        raise ArithmeticError('Increase angular resolution and arithmetic precision')
    log_flux = 2*log_amp + np.log(st/256)-8*np.log(w)
    if return_data:
        amp_phase = -s*log(d).imag - 2*phase.real + np.angle(wratio)
        return log_flux, amp_phase, phase, [(inc,dinc),(out,dout),(h,dh)]
    return log_flux


if __name__ == "__main__":
    if sys.argv[1:] == ["--audit-grid"]:
        cases = [(0.998,x,2) for x in (12,18,24,36,40,70,85,160,320,700,1000)]
        cases += [(j,x,2) for j in (0.7,0.9,0.99) for x in (20,40,70,85)]
        cases += [(0.8,100,m) for m in (3,4,5)] + [(0.9,40,3)]
        cases += [(j,x,2) for j in (0.3,0.5,0.7,0.9,0.99) for x in (700,1000)]
    elif len(sys.argv) == 4:
        cases = [(float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]))]
    elif len(sys.argv) == 1:
        cases = [(0.998,x,2) for x in (12,18,24,36,40,70,85)]
    else:
        sys.exit('usage: independent_flux.py [--audit-grid | j x m]')
    for j,x,m in cases:
        vals = [reflectivity(j,x,m,refined) for refined in (False,True)]
        print(f"{j:g} {x:g} {m} {vals[0]:.13f} {vals[1]:.13f}", flush=True)
