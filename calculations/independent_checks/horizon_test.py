"""Full complex horizon Cauchy vector at u=-1/2 with the Frobenius-fixed scalar C_H (no fitted scalar)."""
import cmath, math, sys
import numpy as np
from scipy.optimize import newton
from scipy.special import erfc
from radial_solver import reflectivity
u=-0.5; z=2j*u
logz=complex(math.log(abs(z)),1.5*math.pi); power=cmath.exp(logz/4)
f=math.sqrt(math.pi)*power*cmath.exp(z/2)*erfc(cmath.exp(logz/2)); g=cmath.exp(-1j*math.pi/4+z/2)*power
fp=(1/(4*z)+0.5)*f-cmath.exp(-z/2)/power; gp=(1/(4*z)+0.5)*g
F=np.array([f,2j*fp]); G=np.array([g,2j*gp]); H=1j*F-2j*cmath.exp(1j*math.pi/4)*math.sqrt(math.pi)*G
kappa=-0.25; s=-2; v=-3; m=2
def node(j,x,refined):
    nu=x/2; sig=math.sqrt((1-j)*(1+j)); rp,rm=1+sig,1-sig; b=-1j*j
    delta=lambda r:(r-rp)*(r-rm); S=lambda r:r*r+j*j
    Lp,Lm=cmath.log(b-rp),cmath.log(b-rm)
    Xb=b+(rp*Lp-rm*Lm)/sig
    Fb=-j*(Lp-Lm)/sig+1j*(Lp+Lm)-3.5j*cmath.log(-2j*j)-0.25j*math.log(2)-math.pi/4
    disp=lambda t:t+(rp*np.log1p(t/(b-rp))-rm*np.log1p(t/(b-rm)))/sig
    t=newton(lambda d:disp(d)-u/nu,math.sqrt(-2*u/nu),fprime=lambda d:S(b+d)/delta(b+d),tol=8e-14)
    r=b+t
    logflux,amparg,I,values=reflectivity(j,x,2,refined,r,True)
    K=nu*S(r)-2*j
    value,dr=values[2]; sign=-1; d_power=1
    logS=cmath.log(r-1j*j)+cmath.log(r+1j*j)
    log_field=d_power*(cmath.log(r-rp)+cmath.log(r-rm))+logS/2+sign*1j*I
    logNm=sign*1j*(nu*Xb+Fb)+0.25*cmath.log(2j*nu)
    pH=nu-m*j/(2*rp)-1j*s*sig/(2*rp)
    logCH=0.5*cmath.log(pH/nu)+0.5*math.log(2*rp)-(s+v/2)*cmath.log(rp-1j*j)-(s-v/2)*cmath.log(rp+1j*j)
    ld=(d_power*(2*r-2)/delta(r)+r/S(r)+sign*1j*K/delta(r)+dr/value)
    vec=value*cmath.exp(log_field-logNm-2j*math.pi*kappa-logCH)*np.array([1,ld*delta(r)/(nu*S(r))])
    ratio=np.vdot(H,vec)/np.vdot(H,H)   # best-fit complex scalar, for information only
    return np.linalg.norm(vec-H)/np.linalg.norm(H), abs(ratio), cmath.phase(ratio)
for j in (0.7,0.9,0.998):
    for x in (40,85,160,320):
        for refined in (False,True):
            e,a,ph=node(j,x,refined); print(f"{j} {x} {int(refined)} {e:.6f} {a:.6f} {ph:+.6f}",flush=True)
