"""Exact data behind figures 1 to 3 of the paper. Run: python scripts/paper_counts.py      (a few minutes; needs numpy only)
Writes data/paper_sizes.csv (ground states against size), data/paper_blocks.csv (against the number of cuts, random rings),
data/paper_weak_cuts.csv (one island short on some cuts), data/paper_ratio.csv (states and gap against a/b) and
data/paper_levels.csv (energies of the 2k states with all dipole pairs).
Counts use nearest neighbours and are exact; the couplings of the rings are whole numbers with a/b = 0.45 unless another ratio is given."""
import csv
import itertools
import os
import sys
from fractions import Fraction
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import proof_2k_check as C
import block_ring_symmetry as S
import phases_check as P
from stage4_expected import all_pairs, blocks, layout, reference

FIVE = [('U', 3), ('D', 3), ('L', 3), ('R', 1), ('R', 5)]
SKEW = (4, 9, [('U', 2), ('U', 7), ('R', 6), ('D', 5), ('L', 3)])            # five unequal blocks, no symmetry


def write(name, rows):
    with open(ROOT+'/data/'+name, 'w', newline='') as o:
        w = csv.DictWriter(o, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, *rows, sep='\n  ', flush=True)


def count(isl, a=9, b=20):
    return C.levels(len(isl), C.couplings(isl, a, b), 0)


def symmetry(isl):
    """names of the elements of the square's point group that keep the layout"""
    return S.spacegroup([(v, w, 'x' if v[1] == w[1] else 'y') for v, w in isl])


def crossing(isl, cuts, p):
    """for every cut the island that touches its outermost cut point"""
    n = max(C.dist(v, p) for i in isl for v in i)
    out = []
    for s, c in cuts:
        v = {'U': (c, p+n), 'D': (c, 1-n), 'R': (p+n, c), 'L': (1-n, c)}[s]
        out.append(next(i for i in isl if v in i))
    return out


def block_states(isl, l, k):
    """energies of the 2k states with one violated cut, all pairs"""
    r, g = reference(isl), blocks(isl)
    R = np.zeros((k, len(isl)))
    R[g, np.arange(len(isl))] = r
    G = R@all_pairs(isl, l)@R.T
    links = {tuple(sorted((g[q[0][0]], g[q[1][0]]))) for q in C.arms(isl).values() if len(q) == 2 and q[0][2] == q[1][2]}
    e = [z@G@z/2 for z in (np.array(t) for t in itertools.product((1, -1), repeat=k)) if sum(z[i] == z[j] for i, j in links) == 1]
    assert len(e) == 2*k
    return np.sort(e)


if __name__ == '__main__':
    rows = []
    for h in range(1, 7):                                                    # odd cylinder of circumference 9 and height h
        for cols, t in (((), 'odd cylinder, no cuts'), ((0, 4), 'odd cylinder, two cuts')):
            isl = S.cylinder(9, h, cols)
            rows.append(dict(system=t, size=h, islands=len(isl), states=S.W(isl)))
    for n in range(2, 7):
        isl = C.ring(n, 5, FIVE)
        rows.append(dict(system='ring, five cuts', size=n, islands=len(isl), states=count(isl)[0][1]))
    write('paper_sizes.csv', rows)

    rng, rows, seen = np.random.default_rng(3), [], {}
    while min(seen.get(k, 0) for k in range(3, 10)) < 6:
        n, p = int(rng.integers(2, 5)), int(rng.integers(2, 8))
        cuts = [(s, c) for s in 'URDL' for c in range(1, p+1) if rng.random() < .35]
        k = len(cuts)
        if not 3 <= k <= 9 or seen.get(k, 0) == 6 or any(s == t and d == c+1 for s, c in cuts for t, d in cuts):
            continue
        isl = C.ring(n, p, cuts)
        seen[k] = seen.get(k, 0)+1
        rows.append(dict(k=k, n=n, p=p, islands=len(isl), symmetries=len(symmetry(isl)), states=count(isl)[0][1]))
    write('paper_blocks.csv', sorted(rows, key=lambda r: (r['k'], r['islands'])))

    rows = []
    n, p, cuts = SKEW
    isl = C.ring(n, p, cuts)
    assert symmetry(isl) == ['E']
    ends = crossing(isl, cuts, p)
    for m in range(6):                                                       # one island short on m of the five cuts, every choice of cuts
        for pick in itertools.combinations(range(5), m):
            cut = [x for x in isl if x not in {ends[i] for i in pick}]
            (e, w), (f, _) = count(cut)
            rows.append(dict(short_cuts=m, which=' '.join(map(str, pick)), islands=len(cut), states=w))
    write('paper_weak_cuts.csv', rows)

    rows = []
    for p, cuts in ((5, [('U', 3), ('D', 3), ('L', 3)]), (1, [('U', 1), ('D', 1), ('L', 1)])):
        isl = C.ring(4, p, cuts)
        for r in sorted({Fraction(i, 40) for i in range(16, 32)}|{Fraction(2, 3), Fraction(65, 100), Fraction(66, 100)}):
            a, b = r.numerator, r.denominator
            e0 = C.check_layout(isl, 4, p, cuts, a, b)
            (e, w), (f, _) = count(isl, a, b)
            assert (w, e-e0) == P.formula(4, p, cuts, a, b)
            rows.append(dict(k=3, n=4, p=p, a=a, b=b, ratio=round(float(r), 6), states=w, gap_over_b=round((f-e)/b, 6)))
    write('paper_ratio.csv', rows)

    rows = []
    for name, (n, p, cuts) in {'k=3': (4, *layout(3)), 'k=5': (4, *layout(5)), 'k=7': (4, *layout(7)), 'k=5, no symmetry': SKEW}.items():
        isl = C.ring(n, p, cuts)
        for l in (0, .65):
            e = block_states(isl, l, len(cuts))
            for x in e-e[0]:
                rows.append(dict(layout=name, l=l, islands=len(isl), symmetries=len(symmetry(isl)), energy=round(float(x), 6)))
    write('paper_levels.csv', rows)
