"""Momentum-resolved finite checks for primitive color sequences.
The tag 2 denotes the distinguished surviving spin. Matched pairs are
summed over their colors in normalized symmetric states. No use is made
of a gap formula to compute an eigenvalue.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import math
import numpy as np
import scipy
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def signed_words(N, h, b):
    # Sign words after the tagged up, tested by a prefix height constraint.
    a = [2] + [0]*(N-1)

    def rec(pos, height, d):
        if pos == N:
            assert d == 0 and height == h-1
            yield tuple(a)
            return
        remaining = N - pos
        if d <= 2*(remaining-1):
            a[pos] = 1
            yield from rec(pos+1, height+1, d)
        if d >= 2 and height > 0:
            a[pos] = -1
            yield from rec(pos+1, height-1, d-2)
        if b == 1 and d >= 1 and d-1 <= 2*(remaining-1):
            a[pos] = 0
            yield from rec(pos+1, height, d-1)
    yield from rec(1, 0, N-h)


def matrix(N, d, b, u, s, q):
    h = N-b*d
    k = 2*math.pi*q/math.lcm(b,N)
    words = list(signed_words(N,h,b))
    ids = {w:i for i,w in enumerate(words)}
    expected = 0
    for j in range((N-h)//2+1):
        ell = h-1+2*j
        if b == 2 and ell != N-1:
            continue
        expected += math.comb(N-1,ell)*h*math.comb(2*j+h,j)//(2*j+h)
    assert len(ids) == len(words) == expected
    row, col, entries, diag, mass = [], [], [], [], []
    for i, w in enumerate(words):
        F = w.count(0)
        mass.append(u**(F/2)*s**((N-h-F)/4))
        val = 0.

        def move(indices, segment, shift, rate, weight):
            nonlocal val
            val += rate
            t = list(w)
            for j, letter in zip(indices, segment):
                t[j] = letter
            assert t[shift] == 2
            v = tuple(t[shift:] + t[:shift])
            row.append(i)
            col.append(ids[v])
            entries.append(-weight * np.exp(1j*k*shift))

        for r in range(N):
            a, c = w[r], w[(r+1)%N]
            if b == 2:
                t = w[(r+2)%N]
                idx = (r,(r+1)%N,(r+2)%N)
                if a == 1 and c == -1:
                    move(idx,(t,a,c),-2 if t == 2 else 0, .5,.5)
                if c == 1 and t == -1:
                    move(idx,(c,t,a),2 if a == 2 else 0, .5,.5)
            else:
                idx = (r, (r+1)%N)
                if (a == 0) != (c == 0):
                    move(idx,(c,a),int(a == 2)-int(c == 2),.5,.5)
                elif a == c == 0:
                    move(idx,(1,-1),0,s/(1+u*u),u*math.sqrt(s)/(1+u*u))
                elif a == 1 and c == -1:
                    move(idx,(0,0),0,u*u/(1+u*u),u*math.sqrt(s)/(1+u*u))
        diag.append(val)
    n = len(words)
    op = sp.coo_matrix((entries,(row,col)),shape=(n,n)).tocsr() + sp.diags(diag)
    assert abs(op-op.conj().T).max() < 1.e-12
    m = np.array(mass)
    assert np.linalg.norm((sp.diags(diag)-abs(op-sp.diags(diag)))@m) < 1.e-8
    return op, m/np.linalg.norm(m)


def check(N, d, b, u=1., s=2, q=1):
    op, w = matrix(N,d,b,u,s,q)
    if len(w) <= 192:
        vals, vecs = np.linalg.eigh(op.toarray())
        y = vecs[:,0]
    else:
        rng = np.random.default_rng(11407+N*d)
        vs = w + .0001*rng.standard_normal(w.shape)
        vals, vecs = eigsh(op,k=1,v0=vs,tol=1.e-9,maxiter=5000,which="SA")
        y = vecs[:,0]
    residual = np.linalg.norm(op@y-vals[0]*y)
    assert residual < 1.e-9 and vals[0]>0
    h = N - b*d
    ansatz = d*2*math.sin(math.pi*b*q/(math.lcm(b,h)*N))**2
    wave = 2*math.sin(math.pi*math.gcd(b,N)/((N-b)*N))**2
    if d == 1:
        assert abs(vals[0]-ansatz) < 1.e-10
    assert vals[0] <= ansatz + 5.e-9
    print("MF"[b-1],N,d,q,len(w),f"{vals[0]:.12e}",
          f"{vals[0]/wave:.7f}",f"{vals[0]/ansatz:.7f}",f"{residual:.2e}", flush=True)


if __name__ == "__main__":
    print("numpy", np.__version__, "scipy", scipy.__version__)
    print("model N d q dim energy ratio_to_single ratio_to_leading residual")
    for b, sizes in [(1,(12,20,32,48)),(2,(12,20,32,48,15,25))]:
        for d in (1,2,3,4):
            for N in sizes:
                if d == 4 and N>25:
                    continue
                check(N,d,b)
        for r in (2,3):
            check(24,3,b,q=r)
    print("PASS primitive signed blocks")
