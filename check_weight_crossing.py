"""Compare the two-flat scalar equation with independent projected matrices."""
from check_bands import matrix
from scipy.sparse.linalg import eigsh
from scipy.optimize import brentq
from math import sin, cos, sinh, tanh, asinh, sqrt, pi
import numpy as np


def test(N,s):
    h = N-2
    phase = 2*pi/(N*h)
    C = cos(phase)
    cap = 4*sin(phase/2)**2
    unit = 2*sin(pi/(N*(N-1)))**2

    def G(E):
        t = 2*asinh(.5*sqrt(max(0.,(cap-E)/C)))
        return C*sinh(t)*tanh(.5*h*t)

    B = G(unit)/unit - .5
    critical = (unit+s/B)/(1-unit)
    maxerr = 0.
    ratios = []
    for scale in (.8,1.,1.25):
        usq = critical*scale
        beta = 1/(1+usq)
        a = usq*beta
        ratio = brentq(lambda z:G(z*unit)/unit-z*(.5+s*beta/(a-z*unit)),
                       0.,cap/unit,xtol=1.e-14)
        op,m = matrix(N,2,1,sqrt(usq),s,1)
        vals,vecs = eigsh(op,k=1,which="SA",v0=m,tol=2.e-12)
        resid=np.linalg.norm(op@vecs[:,0]-vals[0]*vecs[:,0])
        assert resid<1.e-9
        error=abs(vals[0]/unit-ratio)
        assert error < 1.e-7, (N,s,scale,ratio,vals[0]/unit)
        maxerr=max(maxerr,error)
        ratios.append(ratio)
    assert ratios[0]<1<ratios[-1] and abs(ratios[1]-1)<1.e-12
    print(N,s,f"{critical:.10f}", f"{(N*critical/(2*s)-1)*N:.8f}",
          *(f"{x:.9f}" for x in ratios),f"{maxerr:.2e}",flush=True)


if __name__ == "__main__":
    print("N s critical_u2 N*(N*u2/(2*s)-1) ratio_low ratio_equal ratio_high max_error")
    for s in (2,3):
        for N in (8,13,22,35,48,65,80):
            test(N,s)
    print("PASS exact crossing vs matrix")
