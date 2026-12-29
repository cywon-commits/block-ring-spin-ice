"""Calculation 4 of the job specification: the ring of five blocks (n = 4) inside a surrounding lattice of 2, 3 or 4 loops.
Run: python scripts/run_host.py       finished runs in data/host are skipped; writes data/host_levels.csv first
An empty loop separates ring and lattice. A link is a straight two-island bridge over it; with links there is one per block, all of the same kind,
and each prefers a block opposite to the lattice. Expected: 2k = 10 states with links, 4k = 20 without."""
import csv
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import ringlib as R

LINKS = (('U', 4), ('U', 12), ('R', 8), ('D', 12), ('D', 4))
N = 4


def sweeps(l, link, t):
    """rings tied to the lattice, thin lattices and long islands mix more slowly"""
    return 480000 if link and t == 2 else 120000 if link or (l and t > 2) else 40000


def jobs():
    return [(l, link, t, s) for t in (2, 3, 4) for link in (1, 0) for l in (.65, 0) for s in (0, 4, 1, 5)]


def name(j):
    return ROOT+'/data/host/l%.2f_link%d_t%d_s%d.npz' % j


def relax(q, x):
    """steepest descent with single flips"""
    x = x.copy()
    h = q['J']@x
    while True:
        d = -2*x*h
        i = d.argmin()
        if d[i] > -1e-9:
            return x
        h -= 2*x[i]*q['J'][:, i]
        x[i] *= -1


def levels(a):
    """energies of the 2k states with the lattice up (the other 2k are their mirror images), after relaxation; above the lowest"""
    mode, l, link, t = a
    q = R.problem(5, N, l, mode, host=t, links=LINKS*link)
    out = []
    for b in q['cb'][:-1]:
        for g in (1, -1):
            x = R.template(q, b)
            x[:q['nr']] *= g
            out.append(R.energy(q, relax(q, x)))
    return dict(model=mode, l=l, links=link*5, loops=t, islands=len(q['isl']), ring=q['nr'], energies=' '.join('%.4f' % (e-min(out)) for e in sorted(out)))


def work(j):
    if os.path.exists(name(j)):
        return None
    l, link, t, s = j
    t0 = time.time()
    q = R.problem(5, N, l, host=t, links=LINKS*link)
    g = ROOT+'/data/host/grid_l%.2f_link%d_t%d.npy' % (l, link, t)
    if not os.path.exists(g):
        np.save(g[:-4]+'_%d.tmp.npy' % os.getpid(), R.temperatures(q, hi=6. if l == 0 else 4.5, ns=1500))
        os.replace(g[:-4]+'_%d.tmp.npy' % os.getpid(), g)
    T = np.load(g)
    r = R.run_pt(q, T, sweeps(l, link, t), 9000+s, 'ordered' if s < 4 else 'random')
    del r['keep']
    for z in ('E2', 'm', 'weak', 'none', 'ends', 'pos', 'agree', 'mhost'):
        r[z] = r[z].astype(np.float32)
    np.savez_compressed(name(j)[:-4]+'.tmp.npz', cb=q['cb'], slicepos=q['pos'], cutpos=q['cutpos'], islands=len(q['isl']), ring=q['nr'], sweeps=sweeps(l, link, t), seed=9000+s, seconds=time.time()-t0, **r)
    os.replace(name(j)[:-4]+'.tmp.npz', name(j))
    return '%s %.0f s, best %.4f, trips %d, temperatures %d' % (os.path.basename(name(j)), time.time()-t0, r['best'], r['trips'].sum(), len(T))


if __name__ == '__main__':
    os.makedirs(ROOT+'/data/host', exist_ok=True)
    with Pool(int(os.environ.get('CORES', 4))) as p:
        rows = p.map(levels, [(m, l, k, t) for m in ('nn', 'all') for l in (0, .65) for k in (1, 0) for t in (2, 3, 4)], chunksize=1)
        with open(ROOT+'/data/host_levels.csv', 'w', newline='') as o:
            w = csv.DictWriter(o, rows[0])
            w.writeheader()
            w.writerows(rows)
        if len(sys.argv) > 1:
            sys.exit()
        J = jobs()
        for i in p.imap(work, J, chunksize=1):
            if i:
                print(i, flush=True)
    print('missing:', sum(not os.path.exists(name(j)) for j in J), 'of', len(J))
