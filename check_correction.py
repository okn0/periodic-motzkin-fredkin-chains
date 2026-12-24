"""Check the small-deficit expansion on several sides of the transition."""
from check_bands import matrix
import math
import sympy as sy
import numpy as np
from scipy.sparse.linalg import eigsh


def formal():
    z, d, a = sy.symbols("z d a")
    h = 1/z-d
    w1 = a*d*(d-1)/(h+1)
    w2 = a**2*d*(d-1)*(d-2)*(d-3)/(2*(h+1)*(h+2))
    mean = sy.series((w1+2*w2)/(1+w1+w2), z, 0, 3).removeO()
    frac = sy.series((1/z-1)/h * (1-2*mean/d), z, 0, 3).removeO().expand()
    second = (frac.subs(a,sy.Rational(1,2))).coeff(z,2)
    assert sy.simplify(frac.coeff(z,1)-(1-2*a)*(d-1)) == 0
    assert sy.simplify(second-(d-1)**2) == 0
    fred = (1/z-2*d)*(1/z-d)/((1/z-1)*(1/z-2))*((1/z-2)/(1/z-2*d))**2
    assert sy.simplify(sy.series(fred,z,0,2).removeO().expand().coeff(z,1)-d+1) == 0
    print("exact series verified", sy.factor(second))


def check(N,d,u,q):
    s=2
    op, start = matrix(N,d,1,u,s,q)
    vals, vec = eigsh(op,k=1,v0=start,which="SA",tol=1.e-11,maxiter=5000)
    err = np.linalg.norm(op@vec[:,0]-vals[0]*vec[:,0])
    wave = 2*math.sin(math.pi/(N*(N-1)))**2
    factor = d*q*q*wave
    ratio = vals[0]/factor
    linear = (ratio-1)*N/(d-1)
    crit = (ratio-1)*N*N
    assert err < 1.e-9
    xi = s/u**2
    h=N-d
    masses = [xi**j*math.factorial(d)*math.factorial(h)/
              (math.factorial(d-2*j)*math.factorial(j)*math.factorial(h+j))
              for j in range(d//2+1)]
    mean = np.average(range(len(masses)),weights=masses)
    bound=h*(d-2*mean)/(N-1)*2*math.sin(math.pi*q/(N*h))**2
    assert vals[0] <= bound+2.e-11
    uncertainty = (err+1.e-13)/factor
    if u >= 2:
        assert ratio - 1 > uncertainty
    else:
        assert ratio - 1 < -uncertainty
    print(N,d,u,q,len(start),f"{ratio:.10f}",f"{linear:.6f}",f"{crit:.6f}",
          f"{(bound-vals[0])/factor:.3e}",f"{err:.2e}",flush=True)


if __name__ == "__main__":
    formal()
    print("N d u q dimension ratio N*(ratio-1)/(d-1) N^2*(ratio-1) test_loss residual")
    for n in (20,32,48,64):
        for d in (2,3):
            for u in (1.5,2.,3.):
                if n>48 and (d>2 or u!=2.):
                    continue
                check(n,d,u,1)
    print("PASS correction")
