"""Calculation 1 of the job specification: couplings a and b of real islands from relaxed micromagnetic states of one vertex.
Run: python scripts/run_micromag.py       writes data/micromag.csv

Four islands around a vertex have four kinds of states. With pair couplings a (collinear) and b (perpendicular), s = +1 for an outward island:
  E1 = E0+2a-4b (two in, two out, opposite islands alike)   E2 = E0-2a (two in, two out, straight)   E3 = E0   E4 = E0+2a+4b
Three unknowns and four energies test the pair model: E1+E4+2 E2-4 E3 = 0.

The proof for the block ring needs only three costs, which are also computed directly from relaxed states, without any pair model:
  cut     a violated cut: two collinear islands head to head (or tail to tail) minus head to tail         2a in the pair model
  break3  the wall passing a vertex with three islands: cheapest broken state minus the ordered one         2(b-a)
  break4  the wall passing a vertex with four islands: E2-E1                                                4(b-a)
The wall stays on a cut if cut < break4, and its two ends are loose if break3 < cut.
"""
import csv
import itertools
import os
import sys
import time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import micromag as M
import proof_2k_check as C

EV = 1.602176634e-19
SETS = [('220x80x15', 220, 80, 15, 800e3, 13e-12, 5, 3, (300, 340, 380, 430, 480)),
        ('470x170x2.5', 470, 170, 2.5, 350e3, 2.5e-12, 5, 1, (600, 650, 700, 800, 900)),
        ('470x170x2.5 Ms800', 470, 170, 2.5, 800e3, 13e-12, 5, 1, (600, 800)),
        ('220x80x15 fine', 220, 80, 15, 800e3, 13e-12, 2.5, 3, (300,)),
        ('470x170x2.5 fine', 470, 170, 2.5, 350e3, 2.5e-12, 3.5, 1, (600,))]


def states(places, L, W, t, cell, nz, Ms, A, d, confs):
    nm = 1e-9
    masks = M.islands([(x*d*nm, y*d*nm, v) for x, y, v in places], L*nm, W*nm, t*nm, cell*nm, nz)
    F = M.Film(sum(masks), (cell*nm, cell*nm, t*nm/nz), Ms, A)
    out = []
    for s in confs:                                        # s: +1 outward from the vertex
        best = None
        for seed in (0, 1):
            m = np.random.default_rng(seed).normal(size=(3,)+masks[0].shape)*(.05 if seed == 0 else .3)
            for (x, y, v), q, z in zip(places, masks, s):
                m[1 if v else 0] += (q > 0)*z*np.sign(x+y)
            e, m, it = F.relax(m)
            axis = [(m[1 if v else 0]*q).sum()/q.sum()*np.sign(x+y) for (x, y, v), q in zip(places, masks)]
            assert (np.sign(axis) == s).all()
            if best is None or e < best[0]:
                best = e, np.abs(axis).min(), it
        out.append(best)
    return np.array([o[0] for o in out])/EV*1000, min(o[1] for o in out), max(o[2] for o in out)


R4 = [(.5, 0, False), (0, .5, True), (-.5, 0, False), (0, -.5, True)]
if __name__ == '__main__':
    rows = []
    for name, L, W, t, Ms, A, cell, nz, ds in SETS:
        for d in ds:
            t0 = time.time()
            E, mx, it = states(R4, L, W, t, cell, nz, Ms, A, d, [(1, -1, 1, -1), (1, 1, -1, -1), (1, 1, 1, -1), (1, 1, 1, 1)])
            c = np.linalg.lstsq(np.array([[1, 2, -4], [1, -2, 0], [1, 0, 0], [1, 2, 4]]), E, rcond=None)[0]
            low = (E[2]-E[1])/2, ((E[2]-E[1])-(E[0]-E[2]))/4               # without the rare four-in or four-out state
            P, _, _ = states([R4[0], R4[2]], L, W, t, cell, nz, Ms, A, d, [(1, 1), (1, -1)])
            Q, _, _ = states([R4[0], R4[1]], L, W, t, cell, nz, Ms, A, d, [(1, 1), (1, -1)])
            S, _, _ = states(R4[:3], L, W, t, cell, nz, Ms, A, d, [(1, -1, 1), (1, 1, -1), (1, -1, -1)])       # ordered; broken with the middle island either way
            cost = P[0]-P[1], min(S[1:])-S[0], E[1]-E[0]
            a2, b2 = (P[0]-P[1])/2, (Q[0]-Q[1])/2
            da, db = C.dumbbell(L/d)
            vol = ((L-W)*W+np.pi*W*W/4)*t*1e-27
            D = 1e-7*(Ms*vol)**2/(d*1e-9)**3/EV*1000
            row = dict(island=name, spacing_nm=d, l=round(L/d, 4), a_pair_meV=a2, b_pair_meV=b2, ratio_pair=a2/b2, a_vertex_meV=low[0], b_vertex_meV=low[1], ratio_vertex=low[0]/low[1],
                       ratio_fit4=c[1]/c[2], misfit=(E[0]+E[3]+2*E[1]-4*E[2])/(4*c[2]), ratio_dumbbell=da/db, cut_meV=cost[0], break3_meV=cost[1], break4_meV=cost[2], cut_over_break4=cost[0]/cost[2], cut_over_break3=cost[0]/cost[1], a_point_dipole_meV=2*D, unit_K=low[0]/2/8.617333e-2, least_axial_m=mx, steps=it)
            row = {k: (round(float(v), 5) if isinstance(v, float) else v) for k, v in row.items()}
            rows.append(row)
            print(row, '%.0f s' % (time.time()-t0), flush=True)
            with open(ROOT+'/data/micromag.csv', 'w', newline='') as o:
                w = csv.DictWriter(o, rows[0])
                w.writeheader()
                w.writerows(rows)
