"""Compare the physical Cauchy data at u=-1/2 with the proposed Whittaker waves."""
import cmath
import math
import sys
import importlib.metadata as md
import numpy as np
from scipy.optimize import newton
from scipy.special import erfc
from radial_solver import reflectivity

print("Python", sys.version.split()[0], *(f"{p} {md.version(p)}" for p in ("numpy","scipy","pybhpt")))
print("j x refined Jminus_error Jplus_error H_line_error phase_resid log_flux_resid")
u = -0.5
z = 2j*u
logz = complex(math.log(abs(z)), 1.5*math.pi)
power = cmath.exp(logz/4)
f = math.sqrt(math.pi)*power*cmath.exp(z/2)*erfc(cmath.exp(logz/2))
g = cmath.exp(-1j*math.pi/4+z/2)*power
fp = (1/(4*z)+0.5)*f - cmath.exp(-z/2)/power
gp = (1/(4*z)+0.5)*g
F = np.array([f,2j*fp])
G = np.array([g,2j*gp])
H = 1j*F-2j*cmath.exp(1j*math.pi/4)*math.sqrt(math.pi)*G

def node(j,x,refined):
    nu = x/2
    sig = math.sqrt((1-j)*(1+j))
    rp, rm = 1+sig,1-sig
    b = -1j*j
    delta = lambda r: (r-rp)*(r-rm)
    S = lambda r: r*r+j*j
    Lp,Lm = cmath.log(b-rp),cmath.log(b-rm)
    Xb=b+(rp*Lp-rm*Lm)/sig
    Fb=-j*(Lp-Lm)/sig+1j*(Lp+Lm)-3.5j*cmath.log(-2j*j)-0.25j*math.log(2)-math.pi/4
    def displacement(t):
        return t+(rp*np.log1p(t/(b-rp))-rm*np.log1p(t/(b-rm)))/sig
    t=newton(lambda d: displacement(d)-u/nu,math.sqrt(-2*u/nu),
             fprime=lambda d:S(b+d)/delta(b+d),tol=8e-14)
    assert abs(nu*displacement(t)-u)<2e-11
    r=b+t
    logflux,amparg,I,values = reflectivity(j,x,2,refined,r,True)
    K=nu*S(r)-2*j
    normalized=[]
    for (value,dr),sign,plane in zip(values,[-1,1,-1],["in","out","h"]):
        # Net power of Delta in psi is -s/2 for in and H, s/2 for out.
        d_power=-sign
        logS=cmath.log(r-1j*j)+cmath.log(r+1j*j)
        log_field=d_power*(cmath.log(r-rp)+cmath.log(r-rm))+logS/2+sign*1j*I
        logN=sign*1j*(nu*Xb+Fb)+sign*(-0.25)*cmath.log(-sign*2j*nu)
        logarithmic_derivative=(d_power*(2*r-2)/delta(r)+r/S(r)+sign*1j*K/delta(r)+dr/value)
        direction=np.array([1,logarithmic_derivative*delta(r)/(nu*S(r))])
        normalized.append(direction if plane=="h" else value*cmath.exp(log_field-logN)*direction)
    inc,out,h=normalized
    h_dist=abs(h[0]*H[1]-h[1]*H[0])/(np.linalg.norm(h)*np.linalg.norm(H))
    predicted_phase=-2*(nu*Xb.real+Fb.real)-3*math.pi/4
    phase=cmath.phase(cmath.exp(1j*(amparg-predicted_phase)))
    depth=1.5*math.pi+j+math.acos(j)/sig
    loglead=math.log(9*math.pi/4096)-10*math.log(j)+4*j*math.acos(j)/sig-5*math.log(nu)-4*depth*nu
    return [np.linalg.norm(inc-F)/np.linalg.norm(F),np.linalg.norm(out-G)/np.linalg.norm(G),
            h_dist, phase,logflux-loglead]

for spin in (.7,.9,.998):
    for energy in (40,85,160,320):
        for refined in (False,True):
            row=node(spin,energy,refined)
            assert np.isfinite(row).all()
            print(f"{spin} {energy} {int(refined)}",*(f"{v:.10g}" for v in row),flush=True)
