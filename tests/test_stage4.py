"""The five tests of the job specification. Run: python tests/test_stage4.py   (a few minutes)"""
import csv
import itertools
import os
import sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import proof_2k_check as C
import ringlib as R
import stage4_expected as X4


def generic(isl, l):
    """a small piece without ring structure: one block, one slice"""
    ref = X4.reference(isl)
    at = C.arms(isl)
    pairs = sorted({tuple(sorted((i[0], j[0]))) for a in at.values() for i, j in itertools.combinations(a, 2)})
    return dict(k=1, isl=isl, nr=len(isl), ref=ref, J=X4.all_pairs(isl, l)*np.outer(ref, ref), sl=np.array([0, len(isl)]), cb=np.array([0, 1]), ends=-np.ones(4, int), clusters=pairs)


def exact_energy(J, T):
    n = len(J)
    x = np.array(list(itertools.product([1, -1], repeat=n)))
    e = .5*np.einsum('ij,jk,ik->i', x, J, x)
    w = np.exp(-(e-e.min())[:, None]/np.asarray(T))
    return (e[:, None]*w).sum(0)/w.sum(0)


def test1():
    for k in (3, 5, 7):
        for n in (3, 4):
            for a, b in ((47, 100), (55, 100)):
                q = R.problem(k, n, 0, 'nn')
                at = C.arms(q['isl'])
                J = np.zeros_like(q['J'])
                for (i, j), x in C.couplings(q['isl'], a/32, b/32).items():       # exact in the programs' rounding
                    J[i, j] = J[j, i] = x*q['ref'][i]*q['ref'][j]
                q['J'] = J
                e0 = C.levels(len(q['isl']), C.couplings(q['isl'], a, b), 0)[0]
                r = R.run_pt(q, np.geomspace(.02, 12, 34), 30000, 5, keep=2000)
                states = np.unique(r['keep'], axis=0)
                E = .5*np.einsum('ij,jk,ik->i', states, J, states)
                g = int((E < E.min()+1e-6).sum())
                print('  k=%d n=%d a/b=%.2f: energy %.6f, exact %.6f; ground states met %d, exact %d' % (k, n, a/b, r['best'], e0[0]/32, g, e0[1]), flush=True)
                assert abs(r['best']-e0[0]/32) < 1e-6 and g == e0[1]


def test2():
    T = np.geomspace(.3, 10, 8)
    ring12 = [((x, 1), (x+1, 1)) for x in range(3)]+[((x, 2), (x+1, 2)) for x in range(3)]+[((x, 1), (x, 2)) for x in range(4)]+[((1, 2), (1, 3)), ((2, 2), (2, 3))]
    for l in (0, .5, .8):
        q = generic(ring12, l)
        ex = exact_energy(q['J'], T)
        r = R.run_pt(q, T, 400000, 3)
        err = np.hypot(r['E'].std(1, ddof=1)/r['E'].shape[1]**.5, 1e-4)      # 1e-4: rounding of the couplings and excitations too rare to be sampled
        z = (r['E'].mean(1)-ex)/err
        print('  l=%.1f, %d islands: (sampled - exact)/error' % (l, len(ring12)), z.round(1))
        assert np.abs(z).max() < 4
        t = [R.run_kmc(q, x, s, maxhop=10**9, maxev=2e6)['E'] for x in (2., 5.) for s in range(4)]
        t = np.reshape(t, (2, 4))
        ex = exact_energy(q['J'], [2., 5.])
        print('     single-flip dynamics at T=2, 5:', t.mean(1).round(4), 'exact', ex.round(4))
        assert (np.abs(t.mean(1)-ex) < 4*t.std(1, ddof=1)/2+1e-3).all()


def test3():
    isl = C.ring(3, *X4.layout(5))
    d = np.abs(X4.all_pairs(isl, .01)-X4.all_pairs(isl, 0)).max()
    print('  largest change of a coupling from l = 0 to 0.01: %.1e' % d)
    assert d < 1e-3


def test4():
    five = [('U', 3), ('D', 3), ('L', 3), ('R', 1), ('R', 5)]
    q = R.problem(5, 4, .5, p=5, cuts=five)
    T = R.temperatures(q)
    r = R.run_pt(q, T, 40000, 1)
    P = r['pos'].mean(1)[:, q['cb'][:-1]]
    for t in (.3, 1, 3):
        i = np.abs(T-t).argmin()
        print('  %d islands, T=%.2f: probability of each cut' % (len(q['isl']), T[i]), P[i].round(3))
        assert P[i].min() > .1 and P[i].sum() > .8 if t < 3 else True


def test5():
    q = R.problem(5, 3, .5)
    T = R.temperatures(q)
    T = np.unique(np.r_[T, 3., 4., 5.])
    r = R.run_pt(q, T, 40000, 1)
    for t in (3., 4., 5.):
        i = list(T).index(t)
        e = [R.run_kmc(q, t, s, maxhop=10**9, maxev=3e6)['E'] for s in range(4)]
        se = (np.var(e, ddof=1)/4+r['E'][i].var(ddof=1)/r['E'].shape[1])**.5
        print('  T=%g: energy %.3f by dynamics, %.3f by tempering, error %.3f' % (t, np.mean(e), r['E'][i].mean(), se), flush=True)
        assert abs(np.mean(e)-r['E'][i].mean()) < 4*se


if __name__ == '__main__':
    for f in (test3, test2, test1, test4, test5):
        print(f.__name__, flush=True)
        f()
    print('all tests passed')
