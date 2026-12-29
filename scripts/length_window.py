"""How the island length changes the ground state when all pairs couple. Five cuts, those on the right side at 4 and 12. Run: python scripts/length_window.py
Writes data/length_limits.csv (the two lengths where the ground state changes) and data/length_window.csv: for every length and ring width
  loose   energy of the ordered state with the wall on a cut above the same state after its end islands have relaxed (0: ends are fixed, 2k states)
  block   lowest energy of a wall inside a block above the lowest one on a cut (negative: the wall leaves the cuts)
For neighbours only the ends come loose at l = 0.326 and the wall leaves at l = 0.90."""
import csv
import os
import sys
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT+'/src', ROOT+'/scripts']
import ringlib as R
from wall_cost import relax
CUTS = [('U', 8), ('D', 8), ('L', 8), ('R', 4), ('R', 12)]


def work(a):
    n, l, mode = a
    q = R.problem(5, n, l, mode, 15, CUTS)
    S, cb = len(q['sl'])-1, q['cb'][:-1]
    P = np.array([R.template(q, b) for b in range(S)])
    cut = [(R.energy(q, P[b]), R.energy(q, relax(q['J'], P[b]))) for b in cb]
    low, inside = min(c[1] for c in cut), []
    for b in range(S):
        if min(min((b-c) % S, (c-b) % S) for c in cb) < 2:
            continue
        x = relax(q['J'], P[b])
        o = abs(P@x)
        w = np.nonzero(o == o.max())[0]
        if min(min((v-c) % S, (c-v) % S) for v in w for c in cb) >= 2:
            inside.append(R.energy(q, x))
    return dict(model=mode, n=n, l=l, loose=round(max(c[0]-c[1] for c in cut), 5), split=round(max(c[1] for c in cut)-low, 5), block=round(min(inside)-low, 5))


if __name__ == '__main__':
    J = [(n, round(l, 3), m) for m in ('all', 'nn') for n in (3, 4, 5, 6) for l in np.arange(.3, .92, .05 if m == 'nn' else .025)]
    with Pool(int(os.environ.get('CORES', 4))) as p:
        rows = p.map(work, J, chunksize=1)
    with open(ROOT+'/data/length_window.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, rows[0])
        w.writeheader()
        w.writerows(rows)
    for m in ('all', 'nn'):
        for n in (3, 4, 5, 6):
            r = [x for x in rows if x['n'] == n and x['model'] == m]
            print(m, n, ' '.join('%.3f:%.2f/%.2f' % (x['l'], x['loose'], x['block']) for x in r))

    def cross(n, key, sign, lo, hi):
        for _ in range(9):
            m = (lo+hi)/2
            v = work((n, m, 'all'))[key]
            lo, hi = (lo, m) if (v > 1e-6) == (sign > 0) else (m, hi)
        return (lo+hi)/2
    limits = [dict(n=n, model='all', loose_above=round(cross(n, 'loose', 1, .55, .65), 3), leaves_above=round(cross(n, 'block', -1, .65, .9), 3)) for n in (3, 4, 5, 6)]
    with open(ROOT+'/data/length_limits.csv', 'w', newline='') as o:
        w = csv.DictWriter(o, limits[0])
        w.writeheader()
        w.writerows(limits)
    print(limits)
