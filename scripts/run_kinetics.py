"""Calculation 3 of the job specification: how long the wall stays on a cut when only single islands flip.
Run: python scripts/run_kinetics.py       finished runs in data/kmc are skipped
The rate of an island is exp(-dE/2T) in units of nu0*exp(-Eb/kT), so times are in units of exp(Eb/kT)/nu0."""
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import ringlib as R

TS = {0: (3.5, 3.0, 2.6, 2.3, 2.0, 1.8), .65: (2.3, 2.0, 1.75, 1.55, 1.4, 1.25)}
SEEDS, HOPS, SECONDS = 16, 30, 60


def jobs():
    return [(5, n, l, T, s) for i in range(6) for n in (3, 4, 5, 6) for l in (.65, 0) for T in TS[l][i:i+1] for s in range(SEEDS)]


def name(j):
    return ROOT+'/data/kmc/k%d_n%d_l%.2f_T%.2f_s%02d.npz' % j


def work(j):
    if os.path.exists(name(j)):
        return None
    k, n, l, T, s = j
    t = time.time()
    q = R.problem(k, n, l)
    r = R.run_kmc(q, T, 5000+s, maxhop=HOPS, maxev=1e12, maxsec=SECONDS)
    np.savez_compressed(name(j)[:-4]+'.tmp.npz', cb=q['cb'], islands=len(q['isl']), seed=5000+s, seconds=time.time()-t, **r)
    os.replace(name(j)[:-4]+'.tmp.npz', name(j))
    return '%s %.0f s, %d hops, %.1e events, disordered %.2f' % (os.path.basename(name(j)), time.time()-t, len(r['hop']), r['events'], r['none'])


if __name__ == '__main__':
    os.makedirs(ROOT+'/data/kmc', exist_ok=True)
    J = jobs()
    with Pool(int(os.environ.get('CORES', 4))) as p:
        for i in p.imap(work, J, chunksize=1):
            if i:
                print(i, flush=True)
    print('missing:', sum(not os.path.exists(name(j)) for j in J), 'of', len(J))
