"""Energy per row of an infinite straight wall, inside a block and on a cut, as sums over all pairs of islands.
Run: python scripts/wall_sum.py        under a minute; writes data/wall_sum.csv
The wall in a block costs n * (block - cut) + constant more than on a cut. With neighbours only the two sums are 4b - 4a and 2a.
ring_4_6, ring_8_10: the same slope measured on five-block rings, from n = 4 to 6 (data/wall_cost.csv) and from n = 8 to 10 (computed here)."""
import csv
import os
import sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/scripts')
import wall_cost as W


def pair(d, ma, mb, l):
    """energy of two dumbbells of length l (l = 0: point dipoles) at distance d; collinear neighbours at distance 1 have size 2"""
    if l == 0:
        r = np.hypot(d[:, 0], d[:, 1])
        return ((ma*mb).sum(-1)-3*(d*ma).sum(-1)*(d*mb).sum(-1)/r**2)/r**3
    e = 0
    for sa in (1, -1):
        for sb in (1, -1):
            q = d+sb*l/2*mb-sa*l/2*ma
            e = e+sa*sb/np.hypot(q[:, 0], q[:, 1])
    return e*2/(1/(1-l)+1/(1+l)-2)


def lattice(R):
    """square ice in its ground state: midpoints and moments"""
    i, j = [q.ravel() for q in np.meshgrid(np.arange(-R, R+1), np.arange(-R, R+1), indexing='ij')]
    s = np.where((i+j) % 2, -1., 1.)
    return np.r_[np.c_[i+.5, j], np.c_[i, j+.5]], np.r_[np.c_[s, 0*s], np.c_[0*s, -s]]


def wall(l, R, cut, near=False):
    """energy per row to reverse everything right of the column x = 0. In a block every second island of that column goes with the right
    side; on a cut the column is empty. On a cut the sign is that of the violated cut above the satisfied one.
    near: neighbours at a vertex only."""
    P, M = lattice(R)
    x, y = P.T
    if cut:
        P, M, x, y = [q[x != 0] for q in (P, M, x, y)]
    S = (x > 0) | ((x == 0) & (np.floor(y) % 2 == 0))
    e = 0
    for i in np.where(S & (y >= 0) & (y < 2) & (x < R/2))[0]:
        w = ~S & (abs(y-y[i]) <= R-3)
        if near:
            d = P-P[i]
            w &= (np.hypot(*d.T) < .8) | (np.isclose((d*d).sum(1), 1) & np.isclose(abs((d*M[i]).sum(1)), 1))
        e += pair(P[w]-P[i], M[i], M[w], l).sum()
    return e if cut else -e


def main():
    L = (0, .3, .5, .65, .8, .85, .9)
    with Pool(int(os.environ.get('CORES', 4))) as p:
        thick = {(r['l'], r['n']): r['block_mean'] for r in p.imap(W.work, [(5, n, l, 'all') for l in L[:5] for n in (8, 10)])}
    thin = {(float(r['l']), int(r['n'])): float(r['block_mean']) for r in csv.DictReader(open(ROOT+'/data/wall_cost.csv')) if r['k'] == '5' and r['model'] == 'all'}
    rows = []
    for l in L:
        a, b = 2., abs(pair(np.array([[.5, .5]]), np.array([1., 0]), np.array([[0, 1.]]), l)[0])
        assert abs(wall(l, 8, False, True)-(4*b-4*a)) < 1e-9 and abs(wall(l, 8, True, True)-2*a) < 1e-9
        (b1, c1), (b2, c2) = [(wall(l, R, False), wall(l, R, True)) for R in (18, 36)]
        B, C = b2+(b2-b1)/3, c2+(c2-c1)/3                                   # what is left out falls as 1/R^2
        r = dict(l=l, block=B, cut=C, per_loop=B-C, neighbours_only=4*b-6*a, ring_4_6='', ring_8_10='')
        if (l, 8) in thick:
            r.update(ring_4_6=(thin[l, 6]-thin[l, 4])/2, ring_8_10=(thick[l, 10]-thick[l, 8])/2)
        rows.append({k: v if v == '' or k == 'l' else round(float(v), 4) for k, v in r.items()})
        print(*rows[-1].values())
    with open(ROOT+'/data/wall_sum.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, rows[0])
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    main()
