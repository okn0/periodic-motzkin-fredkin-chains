"""Full periodic Hamiltonians from local projectors. Run with Python -B.
No sector or variational reduction is used to assemble the matrices.
Outputs are written only on stdout. Counts are exact, eigenvalues numerical.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import itertools
import math
from collections import Counter
import numpy as np
import scipy
import scipy.sparse as sp
import scipy.sparse.linalg as sl
import scipy.linalg as la


def survivors(word):
    """Delete from a list with the boundary bond checked explicitly."""
    r = [v for v in word if v]
    while len(r) > 1:
        for i, x in enumerate(r):
            if x > 0 and x == -r[(i+1) % len(r)]:
                if i+1 == len(r):
                    r = r[1:-1]
                else:
                    del r[i:i+2]
                break
        else:
            break
    return tuple(r)


def least_period(r):
    return next(i for i in range(1, len(r)+1) if r == r[i:] + r[:i])


def descriptor(word):
    r = survivors(word)
    if not r:
        return "balanced", 0, 0
    return ("pure" if min(r) * max(r) > 0 else "mixed", len(r), least_period(r))


def local_terms(s, b, u):
    alph = tuple(range(-s, 0)) + (() if b == 2 else (0,)) + tuple(range(1, s+1))
    colors = range(1, s+1)
    table = {}

    def add(v, w, c=1.0):
        # Projector on c|v>-|w>.
        den = 1 + c*c
        table.setdefault(v, []).append((w, c*c/den, -c/den))
        table.setdefault(w, []).append((v, 1/den, -c/den))

    for x in alph:
        if b == 1 and x:
            add((x, 0), (0, x))
        if b == 2:
            for c in colors:
                add((c, -c, x), (x, c, -c))
    for c in colors:
        if b == 1:
            add((c, -c), (0, 0), u)
        else:
            for e in range(c+1, s+1):
                add((c, -c), (e, -e))
    return alph, table


def column(w, table, b):
    N = len(w)
    diag = 0.
    for i in range(N):
        j = (i+1) % N
        if w[i] > 0 > w[j] and w[i] != -w[j]:
            diag += 1
        for k in range(2, b+2):
            indices = tuple((i+a) % N for a in range(k))
            v = tuple(w[t] for t in indices)
            for target, d, z in table.get(v, ()):
                y = list(w)
                for t, a in zip(indices, target):
                    y[t] = a
                diag += d
                yield tuple(y), z
    if diag:
        yield w, diag


def component(seed, table, b, u, visited):
    queue, index = [seed], {seed: 0}
    row, col, values, amp = [], [], [], []
    for j, w in enumerate(queue):
        assert w not in visited
        visited.add(w)
        amp.append(u**(w.count(0)/2))
        for y, coeff in column(w, table, b):
            if y not in index:
                index[y] = len(index)
                queue.append(y)
            row.append(index[y])
            col.append(j)
            values.append(coeff)
    m = len(index)
    if m < 2:
        return None, sum(values)
    mat = sp.csr_matrix((values, (row, col)), shape=(m, m))
    mat.sum_duplicates()
    assert (mat - mat.T).nnz == 0
    return mat, np.asarray(amp)


def first_spectrum(mat, ground):
    """Check the eigenvectors as well as their Rayleigh values."""
    n = mat.shape[0]
    if n <= 160:
        vals, vectors = la.eigh(mat.toarray(), check_finite=False)
    else:
        seed = np.random.default_rng(n+417)
        vals, vectors = sl.eigsh(mat, k=5, which="SA", tol=2e-11,
                                maxiter=10000, v0=seed.standard_normal(n))
        assert vals[-1]-vals[int(ground)] > 1.e-8 or vals[-1] > 0.1
    resid = np.max(np.linalg.norm(mat @ vectors - vectors*vals, axis=0))
    assert resid < 5.e-9 and vals[0] >= -5.e-10
    assert (abs(vals[0]) < 1.e-9) == ground
    energy = vals[int(ground)]
    assert energy > 1.e-10
    return energy, int(np.count_nonzero(abs(vals-energy) < 1.e-9)), resid


def primitive(s, m):
    counts = {1: s}
    for i in range(2, m+1):
        counts[i] = s**i - sum(counts[d] for d in counts if i % d == 0)
    assert counts[m] % m == 0
    return counts[m] // m


def predicted(N, s, b):
    hist = Counter({("pure", N, 1): 2*s**N})
    if N % b == 0:
        hist["balanced", 0, 0] = b
    first = 0
    for h in range(N-b, 0, -b):
        for p in range(1, h+1):
            if h % p:
                continue
            blocks = 2 * math.gcd(b, p) * primitive(s, p)
            hist["pure", h, p] = blocks
            if h == N-b and math.lcm(b, p) == math.lcm(b, h):
                positional = 1 - math.cos(2*math.pi/math.lcm(N,p))
                recolor_tie = b == 2 and abs(s/2 - positional) < 1.e-12
                first += (2 + (s-1 if recolor_tie else 0))*blocks
    return hist, first


def check(N, s, b, u):
    alph, table = local_terms(s, b, u)
    visited, live, stats = set(), Counter(), {}
    best, multiplicity, residual, nontriv = np.inf, 0, 0., 0
    one, only = 0, True
    wave = 1-math.cos(2*math.pi*math.gcd(b, N)/(N*(N-b)))
    for w in itertools.product(alph, repeat=N):
        if w in visited:
            continue
        mat, a = component(w, table, b, u, visited)
        if mat is None:
            if a == 0:
                assert min(w)*max(w) > 0
                live["pure", N, 1] += 1
                continue
            assert a >= 1
            val, mult, label, extremal = a, 1, ("mixed", N, 0), False
        else:
            nontriv += 1
            label = descriptor(w)
            typ, h, p = label
            ground = typ != "mixed"
            assert (np.linalg.norm(mat @ a) < 1.e-8) == ground
            if ground:
                live[label] += 1
            val, mult, res = first_spectrum(mat, ground)
            residual = max(residual, res)
            extremal = typ == "pure" and N-h == b and math.lcm(b,p) == math.lcm(b,h)
            if typ == "pure" and N-h == b:
                exact = 1 - math.cos(2*math.pi / math.lcm(N,p))
                assert abs(exact-val) < 4.e-9, (w, label, exact, val)
                tie = b == 2 and abs(s/2-exact) < 1.e-12
                assert mult == 2 + (s-1 if tie else 0), (label, exact, mult)
                if extremal:
                    one += mult
        if val < best - 1.e-8:
            best, multiplicity, only = val, mult, extremal
        elif abs(val-best) < 1.e-8:
            multiplicity += mult
            only &= extremal
        key = label[0] if label[0] != "pure" else ("d1" if N-label[1] == b else "d2+")
        stats[key] = min(stats.get(key, np.inf), val)
    expected, num = predicted(N, s, b)
    assert live == expected, (live-expected, expected-live)
    assert len(visited) == len(alph)**N
    assert one == num and best <= wave + 1.e-8
    if only:
        assert abs(best-wave) < 1.e-8 and multiplicity == num
    ratios = " ".join(f"{k}:{x/wave:.7f}" for k,x in sorted(stats.items()))
    print("MF"[b-1], s, f"{u:g}", N, len(visited), nontriv, sum(live.values()),
          f"{best:.11f}", f"{best/wave:.9f}", multiplicity, num, only,
          f"{residual:.1e}", ratios, flush=True)


if __name__ == "__main__":
    print("numpy", np.__version__, "scipy", scipy.__version__)
    print("model s u N states nontrivial_blocks zero_modes gap gap/wave mult predicted sole_wave max_resid sector_minima/wave", flush=True)
    import sys
    resume = "--from-fredkin" in sys.argv
    for b, ns in ((1, range(4, 9)), (2, range(4, 10))):
        if resume and b == 1:
            continue
        for length in ns:
            check(length, 2, b, 1.)
    for size, colors, b, u in [(6,2,1,.5),(6,2,1,2.),(6,3,1,1.),(6,3,2,1.)]:
        check(size, colors, b, u)
    print("PASS full enumeration", flush=True)
