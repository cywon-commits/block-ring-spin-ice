"""Layouts and exact reference values for the large runs (stage 4). Needs numpy and proof_2k_check.py (same folder).
Run: python stage4_expected.py      writes stage4_expected.csv next to this file (about two minutes)

Layouts keep the cuts away from the hole corners. a = collinear, b = perpendicular coupling, n = loops, k = cuts, p = hole width.
Expected ground states, nearest neighbours only:
  a/b < 1/2          2k, H-E0 = 2an                                              (proved, see the review document)
  1/2 < a/b < 2/3    8k, H-E0 = 2an-2(4a-2b): the wall stays on one cut and one island at each of its two ends is free to sit on either side
  a/b > 2/3          the wall leaves the cut; moving it into a block changes the energy by (n-2)(4b-6a)    (last two lines: checked only)
"""
import csv
import itertools
import os
import sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import proof_2k_check as C


def layout(k):
    """hole width and cuts, in the coordinates of the review document"""
    return {3: (11, [('U', 6), ('D', 6), ('L', 6)]),
            5: (15, [('U', 8), ('D', 8), ('L', 8), ('R', 2), ('R', 14)]),
            7: (15, [('U', 4), ('U', 12), ('D', 8), ('L', 4), ('L', 12), ('R', 4), ('R', 12)])}[k]


def reference(isl):
    return np.array([(-1 if v[1] == w[1] else 1)*(-1)**(v[0]+v[1]) for v, w in isl])


def all_pairs(isl, l):
    """coupling matrix K of E = sum over pairs K s s', all pairs, collinear neighbours = 2; l = 0: point dipoles, else charges at both ends"""
    P = np.array(isl, float)
    m, e = P.mean(1), P[:, 1]-P[:, 0]
    if l == 0:
        r = m[:, None]-m[None]
        d = np.hypot(r[..., 0], r[..., 1])
        np.fill_diagonal(d, 1)
        K = (e@e.T-3*np.einsum('ik,ijk->ij', e, r)*np.einsum('jk,ijk->ij', e, r)/d**2)/d**3
    else:
        K = 0
        for x, y in itertools.product((1, -1), repeat=2):
            d = np.sqrt((((m+x*l/2*e)[:, None]-(m+y*l/2*e)[None])**2).sum(-1))
            np.fill_diagonal(d, 1)
            K = K+x*y/d*(1-l*l)/l**2
    np.fill_diagonal(K, 0)
    return K


def blocks(isl):
    par = list(range(len(isl)))

    def find(x):
        while par[x] != x:
            x = par[x]
        return x
    for q in C.arms(isl).values():
        for (i, _, h), (j, _, g) in itertools.combinations(q, 2):
            if h != g:
                par[find(i)] = find(j)
    return np.unique([find(i) for i in range(len(isl))], return_inverse=True)[1]


def spread(isl, l, k):
    """largest energy difference between the block states with one broken cut, all pairs included"""
    r, g = reference(isl), blocks(isl)
    R = np.zeros((k, len(isl)))
    R[g, np.arange(len(isl))] = r
    G = R@all_pairs(isl, l)@R.T
    links = {tuple(sorted((g[q[0][0]], g[q[1][0]]))) for q in C.arms(isl).values() if len(q) == 2 and q[0][2] == q[1][2]}
    e = [z@G@z/2 for z in (np.array((1,)+t) for t in itertools.product((1, -1), repeat=k-1)) if sum(z[i] == z[j] for i, j in links) == 1]
    assert len(e) == k
    return np.ptp(e)


if __name__ == '__main__':
    rows = []
    for k, n in itertools.product((3, 5, 7), (3, 4, 5, 6)):
        p, cuts = layout(k)
        isl = C.ring(n, p, cuts)
        row = dict(k=k, n=n, p=p, islands=len(isl), **{'spread_l%.2f' % l: round(spread(isl, l, k), 4) for l in (0, .3, .5, .65, .8)})
        for a, b in ((47, 100), (55, 100), (65, 100), (70, 100)) if n <= 4 else ():
            e0 = C.check_layout(isl, n, p, cuts, a, b)
            (e, w), (f, _) = C.levels(len(isl), C.couplings(isl, a, b), 0)
            cut = 2*a*n-2*max(4*a-2*b, 0)
            assert e-e0 == cut+min(0, (n-2)*(4*b-6*a)) and (w == (2*k if 2*a < b else 8*k)) == (3*a < 2*b)
            row['W_%.2f' % (a/b)], row['gap_%.2f' % (a/b)] = w, (f-e)/b
        rows.append(row)
        print(row, flush=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'stage4_expected.csv'), 'w', newline='') as o:
        w = csv.DictWriter(o, max(rows, key=len))
        w.writeheader()
        w.writerows(rows)
    for l in (.25, .30, .46, .50, .59, .65, .73, .78, .80):
        a, b = C.dumbbell(l)
        print('length %.2f: a/b = %.4f' % (l, a/b))
    print('all checks passed')
