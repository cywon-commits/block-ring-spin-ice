"""Checks of the ground states of a block ring for every coupling ratio r = a/b < 1. Needs numpy and proof_2k_check.py.
Run: python phases_check.py [number of random layouts]       (about a minute for 100)

n loops, hole width p, k cuts (k odd), h_i = number of neighbours of cut i on the hole side that are not corners (0, 1 or 2).
Formulas (energies above E0; M = 4p-k; p >= 2 where the middle range is used):
  r < 1/2                2k                            2an
  r = 1/2, n >= 3        6 sum(1+h_i)                  2an
  1/2 < r < 2/3, n >= 3  4 sum(h_i)                    2a(n-2)+4(b-a),   gap min{2(2a-b), 2(2b-3a)}
  r = 2/3, n >= 3        paths(...) below              4(b-a)(n-1)
  2/3 < r < 1, n >= 3    2^(n+1) M                     4(b-a)(n-1)
  n = 2: r = 1/2         2(4M+3k+sum h_i)              4a
  n = 2: 1/2 < r < 1     8M                            4(b-a)
All couplings here are whole numbers, so energies are exact and compared with tolerance 0. Numbers of states are kept in double
precision; that is exact while every intermediate number is below 2^53, which proof_2k_check.py asserts.
"""
import sys
import numpy as np
import proof_2k_check as C


def paths(n, p, cuts, with_cuts):
    """number of walls from the hole to the outside, counted layer by layer. A gap lies between neighbouring ordinary columns of one side.
    The first loop breaks at an ordinary column 1..p and leaves the wall in the gap left or right of it; a middle loop breaks at one of the two
    columns beside the gap, which moves the wall to the gap beyond, or (with_cuts) at a cut inside the gap; the last loop breaks beside the gap."""
    tot = 0
    for s in 'URDL':
        cs = {c for t, c in cuts if t == s}
        col = [x for x in range(-n-1, p+n+3) if x not in cs]
        w = np.zeros(len(col)-1, int)                              # w[g]: gap between col[g] and col[g+1]
        for g, x in enumerate(col):
            if 1 <= x <= p:
                w[g-1] += 1
                w[g] += 1
        cut = np.array([col[g+1]-col[g] == 2 for g in range(len(w))])
        for _ in range(n-2):
            v = np.zeros_like(w)
            v[1:] += w[:-1]
            v[:-1] += w[1:]
            w = v+w*cut*with_cuts
        tot += 2*w.sum()
    return 2*int(tot)


def formula(n, p, cuts, a, b):
    k, M = len(cuts), 4*p-len(cuts)
    h = sum((c > 1)+(c < p) for _, c in cuts)
    if 2*a < b:
        return 2*k, 2*a*n
    if n == 2:
        return (2*(4*M+3*k+h), 4*a) if 2*a == b else (8*M, 4*(b-a))
    if 2*a == b:
        return 6*(k+h), 2*a*n
    if 3*a < 2*b:
        return 4*h, 2*a*(n-2)+4*(b-a)
    if 3*a == 2*b:
        return paths(n, p, cuts, 1), 4*(b-a)*(n-1)
    assert paths(n, p, cuts, 0) == 2**(n+1)*M
    return 2**(n+1)*M, 4*(b-a)*(n-1)


if __name__ == '__main__':
    rng = np.random.default_rng(7)
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    done = 0
    print(' k n p  q | states at r = 0.49, 1/2, 0.51, 0.60, 0.66, 2/3, 0.70, 0.95')
    while done < want:
        n = int(rng.choice([2, 3, 4], p=[.25, .5, .25]))
        p = int(rng.integers(1 if n == 2 else 2, 8 if n < 4 else 6))
        cuts = [(s, c) for s in 'URDL' for c in range(1, p+1) if rng.random() < .3]
        if len(cuts) % 2 == 0 or len(cuts) < 3 or any(s == t and d == c+1 for s, c in cuts for t, d in cuts):
            continue
        isl = C.ring(n, p, cuts)
        out = []
        for a, b in ((49, 100), (1, 2), (51, 100), (60, 100), (66, 100), (2, 3), (70, 100), (95, 100)):
            e0 = C.check_layout(isl, n, p, cuts, a, b)
            (e, w), (f, _) = C.levels(len(isl), C.couplings(isl, a, b), 0)
            assert (w, e-e0) == formula(n, p, cuts, a, b), (n, p, cuts, a, b, w, e-e0, formula(n, p, cuts, a, b))
            if n >= 3 and b < 2*a and 3*a < 2*b:
                assert f-e == min(2*(2*a-b), 2*(2*b-3*a))
            if 2*a < b:
                assert f-e == min(2*(b-2*a), 4*a*n)
            out.append(w)
        print('%2d %d %d %2d |' % (len(cuts), n, p, sum((c in (1, p)) for _, c in cuts)), out, flush=True)
        done += 1
    print('all checks passed:', done, 'random layouts')
