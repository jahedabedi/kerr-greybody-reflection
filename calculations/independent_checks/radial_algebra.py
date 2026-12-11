"""Symbolic checks starting with the radial Teukolsky coefficients, in M=1."""
import sympy as S

print("SymPy", S.__version__)
r, a, t, y, x, w, s, m, v, L = S.symbols("r a t y x w s m v L", real=True)
I = S.I
Delta, B = r*r-2*r+a*a, r*r+a*a
Xr, K = B/Delta, w*B-a*m
def dx(f):
    return S.diff(f, r)/Xr
def eq(label, lhs, rhs):
    difference = S.factor(S.together(lhs-rhs))
    assert difference == 0 or S.simplify(difference) == 0, (label, difference)
    print("PASS", label)

# W = Delta^(s/2) sqrt(B); psi = W R.
G = (s*S.diff(Delta,r)/(2*Delta)+r/B)/Xr
eq("normal form has no derivative", dx(Xr)/Xr+(s+1)*S.diff(Delta,r)/(Delta*Xr), 2*G)
Qraw = (K*K-2*I*s*(r-1)*K+Delta*(4*I*s*w*r-(2*v*a*w+L)))/B**2
G = s*(r-1)/B+r*Delta/B**2
Q = Qraw-G**2-dx(G)
q = S.factor(S.diff(Q,w,1).subs(w,0)/2)
Q0 = Q.subs(w,0)
eq("coefficient of squared frequency", S.diff(Q,w,2),2)
Fr = -a*m/Delta-I*s*(r-1)/Delta+I*(s+v/2)/(r-I*a)+I*(s-v/2)/(r+I*a)
eq("transport primitive",Fr/Xr,q)
bp=-I*a
eq("critical derivative",Xr.subs(r,bp),0)
eq("quadratic optical coefficient",S.diff(Xr,r).subs(r,bp),-1)
# Regularize before evaluation. This avoids expanding large complex polynomials.
def bvalue(f):
    return S.factor(f.subs(r,bp))

den=r-I*a
qhat=(-2*a*m*B-2*I*s*(r-1)*B+Delta*(4*I*s*r-2*v*a))/(2*den**2)
ghat=(s*(r-1)*B+r*Delta)/den**2
eq("regularized q", (r-bp)**2*q,qhat)
eq("regularized G", (r-bp)**2*G,ghat)
eq("residue delta*q", -bvalue(qhat)/2,I*(s/2-v/4))
eq("simple pole of G in delta", -bvalue(ghat)/2,S.Rational(1,4))
# (r-b)^4 G_X = (Delta/den)*[(r-b)*ghat' - 2*ghat].
raw0hat=(a*a*m*m+2*I*s*(r-1)*a*m-Delta*L)*(r-bp)**2/den**2
eq("regularized frequency-independent raw potential", (r-bp)**4*Qraw.subs(w,0),raw0hat)
eq("regularized optical derivative", (r-bp)**4*dx(G),
   Delta/den*((r-bp)*S.diff(ghat,r)-2*ghat))
Q0lead=bvalue(raw0hat)-bvalue(ghat)**2+2*bvalue(Delta/den)*bvalue(ghat)
eq("double pole of Q0",Q0lead/4,S.Rational(3,16))
eq("infinity transport",S.limit(r*q,r,S.oo),I*s)
eq("infinity potential remainder",S.limit(r*Q0,r,S.oo),0)
R=S.symbols("R",positive=True)
# Use a^2=2R-R^2 at a horizon r=R and A_+=R/(R-1).
BH = 2*R
KH = w*BH-a*m
# At the horizon Delta vanishes, G_X=0 and G=s*(R-1)/BH.
horizon_Q = (KH*KH-2*I*s*(R-1)*KH)/BH**2 - (s*(R-1)/BH)**2
pH = w-a*m/(2*R)-I*s*(R-1)/(2*R)
eq("horizon square",horizon_Q,pH**2)
eq("horizon momentum",horizon_Q.diff(w).subs(w,0)/2,pH-w)
eq("lower imaginary ray", S.im(-I*Xr.subs(r,-I*y)).expand(complex=True),
   -(a*a-y*y)**2/((a*a-y*y)**2+4*y*y))
eq("horizontal ray",S.im(Xr.subs(r,t-I*a)).expand(complex=True),
   2*a*t*t/((t*t-2*t)**2+(2*a*(1-t))**2))
# x=cos(phi), y=sin(phi); e^(i phi)=x+i y. Clear x²+y²=1.
cnum=S.together((B/Delta-a*x/(a*x-1)).subs(r,a*(x+I*y))).as_numer_denom()[0]
eq("circle Xr", S.rem(cnum,y*y+x*x-1,y),0)
eq("circle optical depth derivative",S.im(I*a*(x+I*y)*a*x/(a*x-1)),
   a*a*x*x/(a*x-1))
# Differential residual p^{-1/2}exp(i eta integral p) via log derivatives.
z=S.symbols("z",positive=True)
p=S.Function("p")(z)
for sign in (-1,1):
    dlog=sign*I*p-p.diff(z)/(2*p)
    eq(f"outer residual, sign {sign}", dlog.diff(z)+dlog**2,
       -p*p+3*(p.diff(z)/p)**2/4-p.diff(z,2)/(2*p))
f=S.sqrt(S.pi)*z**S.Rational(1,4)*S.exp(z/2)*S.erfc(S.sqrt(z))
g=z**S.Rational(1,4)*S.exp(z/2-I*S.pi/4)
for name, sol in [('f',f),('g',g)]:
    eq("Whittaker operator "+name,sol.diff(z,2)+(-S.Rational(1,4)-1/(4*z)+3/(16*z*z))*sol,0)
eq("local Wronskian",f*g.diff(z)-f.diff(z)*g,S.exp(-I*S.pi/4))
h=-I*S.sqrt(S.pi)*z**S.Rational(1,4)*S.exp(z/2)*(2-S.erfc(S.sqrt(z)))
eq("clockwise connection",h,I*f-2*I*S.exp(I*S.pi/4)*S.sqrt(S.pi)*g)
c, unknown = S.symbols("c unknown",positive=True)
lam=-6*c+3+S.Rational(3,4)/c+unknown/c**2
T=(((lam+2)**2+4*c*(2-c))*(lam**2+36*c*(2-c))
   +(2*lam+3)*48*c*(2*c-2)+144*(c/a)**2*(1-a*a))
eq("Starobinsky coefficient with arbitrary bounded next angular term",
   S.expand(T).coeff(c,2),144/a**2)
eq("higher Starobinsky powers cancel",sum(S.expand(T).coeff(c,n)*c**n for n in (3,4)),0)
eq("absolute flux coefficient",S.Rational(9,16)*4*S.pi*2/(2*(2*a)**10),9*S.pi/(4096*a**10))
