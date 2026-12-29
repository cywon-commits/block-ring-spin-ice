"""Mesh check of the broken four-arm vertex of the thin islands: 470 x 170 x 2.5 nm, cells of 2.5 nm (the main table uses 5 nm).
Run: python scripts/micromag_mesh.py       about half an hour on four cores; writes data/micromag_mesh.csv
The ordered and the broken vertex are relaxed from straight islands and from islands bent alternately; the lower energy counts."""
import csv
import os
import sys
import time
from multiprocessing import Pool
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT+'/src', ROOT+'/scripts']
import micromag as M
from run_micromag import EV, R4

L, W, THICK, MS, A = 470, 170, 2.5, 350e3, 2.5e-12
STATES = dict(ordered=(1, -1, 1, -1), broken=(1, 1, -1, -1))


def relax(job):
    d, cell, state, bent = job
    t0, nm = time.time(), 1e-9
    masks = M.islands([(x*d*nm, y*d*nm, v) for x, y, v in R4], L*nm, W*nm, THICK*nm, cell*nm, 1)
    F = M.Film(sum(masks), (cell*nm, cell*nm, THICK*nm), MS, A)
    m = np.random.default_rng(3).normal(size=(3,)+masks[0].shape)*.01
    for (x, y, v), q, z, c in zip(R4, masks, STATES[state], (1, -1, 1, -1)):
        k, u = int(v), z*np.sign(x+y)
        m[k] += (q > 0)*u*.9
        m[1-k] += (q > 0)*u*c*.42*bent*(-1 if k else 1)
    e, m, it = F.relax(m, tol=3e-5, steps=6000)
    return dict(spacing_nm=d, cell_nm=cell, state=state, start='bent' if bent else 'straight', energy_meV=round(e/EV*1000, 3), steps=it), time.time()-t0


if __name__ == '__main__':
    rows = []
    with Pool(int(os.environ.get('CORES', 4))) as p:
        for r, t in p.imap(relax, [(d, 2.5, s, b) for d in (600, 650, 700, 800) for s in STATES for b in (0, 1)], chunksize=1):
            rows.append(r)
            print(*r.values(), '%.0f s' % t, flush=True)
            with open(ROOT+'/data/micromag_mesh.csv', 'w', newline='') as o:
                w = csv.DictWriter(o, rows[0])
                w.writeheader()
                w.writerows(rows)
