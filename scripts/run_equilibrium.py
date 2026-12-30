"""Calculation 2 of the job specification: equilibrium by parallel tempering. Run: python scripts/run_equilibrium.py [seconds] [long]
Every run is one file in data/pt (kept in the project folder, not in the repository); finished runs are skipped, so the script can be stopped
and started again. Half of the seeds start from an ordered state with the wall on a random cut, half from random spins.
With the word long: three times longer runs with new random numbers, in data/pt/long, for the curves shown in the paper (at least ten round trips
of every replica between the hottest and the coldest temperature). analyse.py uses them in place of the shorter runs."""
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import ringlib as R

LONG = 'long' in sys.argv
SWEEPS = 300000 if LONG else 100000
SEED = 2000 if LONG else 1000
VERSION = 1


def jobs():
    """k, n, l, mode, seed. Eight seeds up to n = 4, four for the larger rings (seeds 0, 1 ordered and 4, 5 random)"""
    if LONG:
        seeds = lambda n: range(8) if n < 5 else (0, 4, 1, 5)
        return [(5, n, l, 'mid', s) for n, l in ((5, .65), (6, .65), (4, .65), (3, .65), (5, 0), (6, 0), (4, 0), (3, 0)) for s in seeds(n)]+[(5, 5, .65, 'all', s) for s in seeds(5)]
    out = []
    for n in (3, 4, 5, 6):
        seeds = range(8) if n < 5 else (0, 4, 1, 5)
        out += [(5, n, l, 'all', s) for l in (.65, 0, .5, .8, .3) if n < 6 or l != .3 for s in seeds]
        out += [(k, n, .65, 'all', s) for k in (3, 7) if n < 6 for s in seeds]
        out += [(5, n, l, 'nn', s) for l in (.65, 0) for s in seeds]
    out += [(5, n, .65, 'mid', s) for n in (3, 4, 5, 6) for s in ((0, 4, 1, 5) if n > 4 else range(8))]
    return out


def problem(k, n, l, mode):
    """mode 'mid': all pairs, five cuts with those on the right side at 4 and 12 (three islands from the hole corners) instead of 2 and 14"""
    if mode == 'mid':
        return R.problem(k, n, l, 'all', 15, [('U', 8), ('D', 8), ('L', 8), ('R', 4), ('R', 12)])
    return R.problem(k, n, l, mode)


def name(j):
    return ROOT+'/data/pt/'+'long/'*LONG+'k%d_n%d_l%.2f_%s_s%d.npz' % j


def corr_time(w):
    """integrated autocorrelation time (in measurements) of the wall position, seen as a point on a circle"""
    z = np.exp(2j*np.pi*w/(w.max()+1))*(w >= 0)
    z = z-z.mean()
    if abs(z).max() == 0:
        return np.nan
    m = len(z)
    f = np.fft.fft(z, 2*m)
    c = np.fft.ifft(abs(f)**2)[:m].real/np.arange(m, 0, -1)
    c /= c[0]
    t = 1+2*np.cumsum(c[1:])
    i = np.argmax(np.arange(1, m) > 6*t)
    return t[i]


def work(j):
    if os.path.exists(name(j)) or time.time() > END:
        return None
    k, n, l, mode, s = j
    t = time.time()
    q = problem(k, n, l, mode)
    g = ROOT+'/data/pt/grid_k%d_n%d_l%.2f_%s.npy' % (k, n, l, mode)
    if not os.path.exists(g):                                  # the pilot run is the same in every process
        np.save(g[:-4]+'_%d.tmp.npy' % os.getpid(), R.temperatures(q))
        os.replace(g[:-4]+'_%d.tmp.npy' % os.getpid(), g)
    T = np.load(g)
    r = R.run_pt(q, T, SWEEPS, SEED+s, 'ordered' if s < 4 else 'random')
    r['tau'] = np.array([corr_time(r['wall'][:, i]) for i in range(len(T))])
    for z in ('wall', 'keep', 'agree', 'mhost'):
        del r[z]
    for z in ('E2', 'm', 'weak', 'none', 'ends', 'pos'):
        r[z] = r[z].astype(np.float32)
    np.savez_compressed(name(j)[:-4]+'.tmp.npz', cb=q['cb'], slicepos=q['pos'], cutpos=q['cutpos'], islands=len(q['isl']), sweeps=SWEEPS, seed=SEED+s, version=VERSION, seconds=time.time()-t, **r)
    os.replace(name(j)[:-4]+'.tmp.npz', name(j))
    return '%s %.0f s, best %.4f, trips %d' % (os.path.basename(name(j)), time.time()-t, r['best'], r['trips'].sum())


LIMIT = [float(q) for q in sys.argv[1:] if q.replace('.', '', 1).isdigit()]
END = time.time()+LIMIT[0] if LIMIT else np.inf
if __name__ == '__main__':
    J = jobs()
    os.makedirs(os.path.dirname(name(J[0])), exist_ok=True)
    with Pool(int(os.environ.get('CORES', 4))) as p:
        for i in p.imap_unordered(work, J, chunksize=1):
            if i:
                print(i, flush=True)
    print('missing:', sum(not os.path.exists(name(j)) for j in J), 'of', len(J))
