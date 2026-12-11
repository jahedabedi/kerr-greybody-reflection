"""Exact finite jets for arbitrary spin a>0 and symbolic angular indices, M=1, s=-2."""
import sympy as S
a=S.symbols("a",positive=True)
m,q,r=S.symbols("m q r", real=True); v=q-m; i=S.I
half=S.Rational(1,2); l0=-(q*q-m*m-3)/2
rb=-i*a; L=(1+i)/2
sig=r*r+a*a; delta=sig-2*r; f=sig/delta
P=-delta.diff(r)/delta
h=((-2*a*m+4*i*(r-1))*sig+(-8*i*r-2*v*a)*delta)/delta**2
g=(a*a*m*m-4*i*(r-1)*a*m-l0*delta)/delta**2-P.diff(r)/2-P**2/4
def reduce(e): return S.factor(S.cancel(e,extension=i),extension=i)
def coeff(e,r0,deg):
    return reduce(S.diff(e,r,deg).subs(r,r0)/S.factorial(deg))
def check(name,x):
    val=reduce(x)
    assert val==0,(name,val)
    print("exact:",name,flush=True)
# In the tortoise coordinate X, delta=X-Xb=f'(rb)*(r-rb)^2/2+...
kap=-1-v/4
f1=coeff(f,rb,1)
check("simple-pole residue of the frequency-linear potential in X",coeff(h,rb,0)/(2*f1)-2*i*kap)
Qzero=(g+3*(f.diff(r)/f)**2/4-f.diff(r,2)/(2*f))/f**2
check("double-pole coefficient in X", coeff(reduce((r-rb)**4*Qzero),rb,0)*f1**2/4-S.Rational(3,16))
# From t²=4i ∫ f dr and r=rb+L*x, t=x+A*x²+C*x³+...
t2=[reduce(4*i*L**n*coeff(f,rb,n-1)/n) for n in (2,3,4)]
check("quadratic leading optical coordinate",t2[0]-1)
A=reduce(t2[1]/2); C=reduce((t2[2]-A*A)/2)
# H(t)=h L²/(dt/dx)², x=t-A*t²+... ; G(0) contains the Schwarzian.
h0,h1,h2=[reduce(L**(2+k)*coeff(h,rb,k)) for k in (0,1,2)]
K=h0; H1=reduce(h1-4*A*h0)
H2=reduce(h2-4*A*h1+(12*A*A-6*C)*h0-A*H1)
B,E=-2*H1,-H2
G0=reduce(L*L*coeff(g,rb,0)-3*(C-A*A))
check("general index K",K-(-2-v/2))
check("general fixed-disk compatibility at the tip",2*K*E-B*B/4-G0)
n=K-half
CW=reduce(-B*B/4+K*(E-A*B)+(n*n+n+1)*(2*C-3*A*A)/2)
local=(47-12*m*v-9*v*v)/24
check("finite Weber contribution",-4*a*S.re(CW).expand(complex=True)-local)
# In the primitive normalized to vanish at infinity, only poles at +ia
# contribute a finite part at -ia. Establish this decomposition explicitly.
Jprime=reduce((g-(h/(2*f))**2+3*(f.diff(r)/f)**2/4-f.diff(r,2)/(2*f))/(2*f))
J=0
for pole in [i*a,-i*a]:
    regular=reduce(Jprime*(r-pole)**3)
    c3=coeff(regular,pole,0);c2=coeff(regular,pole,1)
    check("vanishing simple-pole residue at "+str(pole),coeff(regular,pole,2))
    part=-c3/(2*(r-pole)**2)-c2/(r-pole)
    J+=part
    if pole==i*a: finite=reduce(part.subs(r,rb))
check("exact rational primitive J'=dJ/dr",J.diff(r)-Jprime)
outer=(m*m-q*q)/4+m+q-S.Rational(1,4)
check("finite outer contribution",4*a*S.im(finite).expand(complex=True)-outer)
print("local (2,2) =",local.subs({m:2,q:-1}),"outer =",outer.subs({m:2,q:-1}))
print("general c_rad =",S.expand(outer+local))
