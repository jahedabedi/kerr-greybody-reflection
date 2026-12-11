"""Certify one clockwise Whittaker connection by Taylor transport in complex balls.

Requires python-flint 0.8.0. The initial data use principal values at z=1.
Only the differential equation, with rational coefficients, is used on the loop.
"""
from flint import __FLINT_VERSION__, __version__, acb, arb, ctx


def advance(center, step, value, derivative, order):
    # 16 z² f'' = (4z²+4z-3) f. The circle of radius 1/2 avoids zero.
    assert abs(center) >= 1 and abs(step) <= arb(1)/8
    coeff = [value, derivative]
    for n in range(order):
        rhs = (4*center**2 + 4*center - 3 - 16*n*(n-1))*coeff[n]
        rhs -= 32*center*(n+1)*n*coeff[n+1]
        if n >= 1:
            rhs += (8*center+4)*coeff[n-1]
        if n >= 2:
            rhs += 4*coeff[n-2]
        coeff.append(rhs/(16*center**2*(n+2)*(n+1)))
    value_out = coeff[order]
    derivative_out = (order+1)*coeff[order+1]
    for n in reversed(range(order)):
        value_out = value_out*step + coeff[n]
        derivative_out = derivative_out*step + (n+1)*coeff[n+1]
    # The infinity norm of the first-order matrix is <= 3/2 on the disk.
    # Thus both f and f' are bounded by exp(3/4) ||(f,f')|| < 3 ||(f,f')||.
    # The Taylor polynomials for both components were truncated at degree order.
    bound = 3*(abs(value) + abs(derivative))
    tail = bound * (arb(1)/4)**(order+1) / (1-arb(1)/4)
    radius = arb(0, tail.upper())
    error = acb(radius, radius)
    return value_out+error, derivative_out+error


def main():
    ctx.prec = 256
    ii = acb(0, 1)
    pi = arb.pi()
    f = acb(pi.sqrt()*(arb(1)/2).exp()*arb(1).erfc())
    df = 3*f/4 - (-arb(1)/2).exp()
    g = (acb(1)/2-ii*pi/4).exp()
    dg = 3*g/4
    value, derivative = f, df
    z = acb(1)
    for direction, count in [(-ii,8), (-1,16), (ii,16), (1,16), (-ii,8)]:
        step = acb(direction)/8
        for _ in range(count):
            value, derivative = advance(z, step, value, derivative, 100)
            z += step
    assert z == 1
    determinant = f*dg-df*g
    assert not determinant.contains(0)
    alpha = (value*dg-derivative*g)/determinant
    beta = (f*derivative-df*value)/determinant
    squared = abs(beta/alpha)**2
    beta_expected = -2*ii*(ii*pi/4).exp()*pi.sqrt()
    assert alpha.overlaps(ii) and beta.overlaps(beta_expected)
    assert squared.overlaps(4*pi) and squared.rad() < arb(10)**-25
    print(f"python-flint {__version__}, FLINT {__FLINT_VERSION__}, precision {ctx.prec} bits")
    print("clockwise loop, 64 steps, Taylor degree 100")
    print("alpha =", alpha)
    print("beta =", beta)
    print("|beta/alpha|^2 =", squared)
    print("radius upper bound =", squared.rad().upper())


if __name__ == "__main__":
    main()
