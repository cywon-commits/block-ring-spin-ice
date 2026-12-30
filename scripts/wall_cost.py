"""Zero-temperature cost of moving the wall from a cut into a block, all pairs and nearest neighbours only.
Run: python scripts/wall_cost.py       writes data/wall_cost.csv (about a minute)

For every slice boundary the ordered pattern with the wall there is relaxed by the best single flip or the best flip of two islands near the wall until
neither lowers the energy. States that leave the block (wall back on a cut, judged as in analyse.py) are dropped.
cut_low, cut_high: lowest and highest of the k cuts; block_low, block_high: the same over the boundaries at least two slices from every cut."""
import csv
import os
import sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT+'/src', ROOT+'/scripts']
import ringlib as R
from run_equilibrium import problem


def relax(J, x):
    x = x.copy()
    h = J@x
    while True:
        d = -2*x*h
        i = d.argmin()
        if d[i] < -1e-9:
            h -= 2*x[i]*J[:, i]
            x[i] *= -1
            continue
        c = np.argsort(d)[:60]                                   # two flips: d_i+d_j+4 J_ij x_i x_j, among the cheapest
        D = d[c][:, None]+d[c][None]+4*J[np.ix_(c, c)]*np.outer(x[c], x[c])
        np.fill_diagonal(D, 0)
        i, j = np.unravel_index(D.argmin(), D.shape)
        if D[i, j] > -1e-9:
            return x
        for v in (c[i], c[j]):
            h -= 2*x[v]*J[:, v]
            x[v] *= -1


def work(a):
    k, n, l, mode = a
    q = problem(k, n, l, mode)
    S, cb = len(q['sl'])-1, q['cb'][:-1]
    P = np.array([R.template(q, b) for b in range(S)])
    E = np.full(S, np.nan)
    for b in range(S):
        x = relax(q['J'], P[b])
        o = abs(P@x)
        w = np.nonzero(o == o.max())[0]                          # boundaries that fit best, as in the simulation
        dist = min(min((v-c) % S, (c-v) % S) for v in w for c in cb)
        if (dist < 2) == (b in cb):
            E[b] = R.energy(q, x)
    far = np.array([min(min((b-c) % S, (c-b) % S) for c in cb) >= 2 for b in range(S)])
    c, f = E[cb], E[far]
    lo = np.nanmin(c)
    return dict(k=k, n=n, l=l, model=mode, cut_low=0., cut_high=np.nanmax(c)-lo, block_low=np.nanmin(f)-lo, block_high=np.nanmax(f)-lo, block_mean=np.nanmean(f)-lo, boundaries=int(np.isfinite(f).sum()), ground=lo)


if __name__ == '__main__':
    J = [(5, n, l, m) for m in ('nn', 'all') for l in (0, .3, .5, .65, .8) for n in (3, 4, 5, 6)]+[(5, n, l, 'mid') for l in (0, .65) for n in (3, 4, 5, 6)]+[(k, n, .65, 'all') for k in (3, 7) for n in (3, 4, 5, 6)]
    with Pool(int(os.environ.get('CORES', 4))) as p:
        rows = []
        for r in p.imap(work, J, chunksize=1):
            rows.append(r)
            print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    with open(ROOT+'/data/wall_cost.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, rows[0])
        w.writeheader()
        w.writerows([{k: round(float(v), 5) if isinstance(v, float) else v for k, v in r.items()} for r in rows])
