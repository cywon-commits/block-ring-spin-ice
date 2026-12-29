"""Checks for "Block rings in square spin ice: exactly 2k ground states". Needs numpy only. Run: python proof_2k_check.py

Notation of the document: hole Q = {1..p}^2, loops C_1..C_n around it, k cuts, a = collinear, b = perpendicular coupling.
Ground states are counted exactly, not sampled. Spins are eliminated one at a time; for every setting of the remaining spins the
two lowest energies and their numbers of states are kept. Couplings that are whole numbers are added without rounding error and
compared with tolerance 0. For other couplings two energies count as equal if they differ by less than TOL.
Numbers of states are kept in double precision, which is exact below 2^53; every intermediate number is checked to stay below.
"""
import itertools
import numpy as np
from collections import defaultdict

TOL = 1e-7
DIPOLE = (2.0, 3*2**.5)                      # point dipoles, lattice spacing and dipole strength 1


def dist(v, p):
    """d(v): distance of v from the hole (larger of the horizontal and vertical distances)"""
    return max(1-v[0], v[0]-p, 1-v[1], v[1]-p, 0)


def ring(n, p, cuts):
    """islands ((x, y), (x', y')) with the left or lower end first; a cut (side, c) has side U, R, D or L and 1 <= c <= p"""
    out = []
    for x in range(1-n, p+n+1):
        for y in range(1-n, p+n+1):
            for w in ((x+1, y), (x, y+1)):
                v = (x, y)
                if not (1 <= dist(v, p) <= n and 1 <= dist(w, p) <= n):
                    continue
                on_cut = any((s == 'U' and x == w[0] == c and y > p) or (s == 'D' and x == w[0] == c and w[1] < 1) or
                             (s == 'R' and y == w[1] == c and x > p) or (s == 'L' and y == w[1] == c and w[0] < 1) for s, c in cuts)
                if not on_cut:
                    out.append((v, w))
    return out


def arms(isl):
    """vertex -> [(island, +1 if it leaves the vertex rightwards or upwards else -1, is it horizontal)]"""
    at = defaultdict(list)
    for i, (v, w) in enumerate(isl):
        h = v[1] == w[1]
        at[v].append((i, 1, h))
        at[w].append((i, -1, h))
    return at


def couplings(isl, a, b):
    """pair of islands -> coefficient of s*s'; s = +1 means right or up"""
    return {(min(i, j), max(i, j)): (a if h == g else b)*s*t
            for l in arms(isl).values() for (i, s, h), (j, t, g) in itertools.combinations(l, 2)}


def lowest_two(e, c, tol):
    """e, c: energies and numbers of states along axis 0 -> the two lowest distinct energies and their numbers"""
    m1 = e.min(0)
    first = e <= m1+tol
    rest = np.where(first, np.inf, e)
    m2 = rest.min(0)
    num = np.stack([(c*first).sum(0), (c*((rest <= m2+tol) & np.isfinite(rest))).sum(0)])
    assert num.max() < 2**53                    # whole numbers below 2^53 are exact in double precision
    return np.stack([m1, m2]), num


def levels(num, J, tol):
    """[(ground energy, number of states), (first excited energy, number of states)] of sum J*s*s' over num spins"""
    fac = {}
    of = defaultdict(set)
    nb = defaultdict(set)
    for q, ((i, j), w) in enumerate(J.items()):
        e = np.full((2, 2, 2), np.inf)
        e[0] = [[w, -w], [-w, w]]
        fac[q] = ((i, j), e, np.isfinite(e)*1.0)
        for x, y in ((i, j), (j, i)):
            of[x].add(q)
            nb[x].add(y)
    new = len(fac)
    left = set(range(num))
    tot_e, tot_c = np.array([0., np.inf]), np.array([1., 0.])
    while left:
        x = min(left, key=lambda z: (len(nb[z]), z))
        left.discard(x)
        vs = [x]+sorted(nb[x])
        e = np.full((2,)+(1,)*len(vs), np.inf)
        e[0] = 0
        c = np.isfinite(e)*1.0
        for q in sorted(of[x]):
            v, fe, fc = fac.pop(q)
            order = sorted(range(len(v)), key=lambda t: vs.index(v[t]))
            shape = [2]+[2 if z in v else 1 for z in vs]
            fe = fe.transpose([0]+[t+1 for t in order]).reshape(shape)
            fc = fc.transpose([0]+[t+1 for t in order]).reshape(shape)
            ij = [(i, j) for i in (0, 1) for j in (0, 1)]
            e, c = lowest_two(np.stack([e[i]+fe[j] for i, j in ij]), np.stack([c[i]*fc[j] for i, j in ij]), tol)
            for z in v:
                of[z].discard(q)
        if len(nb[x]) == 0 and e.shape[1] == 1:                    # a spin without partners
            c = c*2
            e, c = e[:, 0], c[:, 0]
        else:
            e, c = lowest_two(np.concatenate([e[:, 0], e[:, 1]]), np.concatenate([c[:, 0], c[:, 1]]), tol)
        for z in vs[1:]:
            nb[z] = (nb[z] | set(vs[1:]))-{x, z}
        if len(vs) == 1:
            ij = [(i, j) for i in (0, 1) for j in (0, 1)]
            tot_e, tot_c = lowest_two(np.array([tot_e[i]+e[j] for i, j in ij]), np.array([tot_c[i]*c[j] for i, j in ij]), tol)
        else:
            fac[new] = (tuple(vs[1:]), e, c)
            for z in vs[1:]:
                of[z].add(new)
            new += 1
    return [(float(tot_e[i]), int(tot_c[i])) for i in (0, 1)]


def check_layout(isl, n, p, cuts, a, b):
    """properties (A) to (D) of the document for one layout; returns the reference energy E0: every block uniform and every cut satisfied
    (a formal reference: for odd k no state reaches it, and for a > b an ordinary vertex can go lower)"""
    k = len(cuts)
    at = arms(isl)
    cut_points = {v for v, l in at.items() if len(l) == 2 and l[0][2] == l[1][2]}
    want = {{'U': (c, p+j), 'D': (c, 1-j), 'R': (p+j, c), 'L': (1-j, c)}[s] for s, c in cuts for j in range(1, n+1)}
    assert cut_points == want and len(want) == n*k
    for v, l in at.items():                                        # (A) an ordinary vertex has a perpendicular pair
        assert v in cut_points or len({h for _, _, h in l}) == 2

    def key(side, c):                                              # position along a loop, clockwise from the upper left corner
        return {'U': (0, c), 'R': (1, -c), 'D': (2, -c), 'L': (3, c)}[side]
    order = sorted(key(s, c) for s, c in cuts)

    def sector(v):                                                 # which gap between neighbouring cuts holds the ordinary vertex v
        j = dist(v, p)
        s = 'U' if v[1] == p+j else 'R' if v[0] == p+j else 'D' if v[1] == 1-j else 'L'
        return sum(q < key(s, v[0] if s in 'UD' else v[1]) for q in order) % k
    par = list(range(len(isl)))

    def find(x):
        while par[x] != x:
            x = par[x]
        return x
    for v, l in at.items():
        for (i, _, h), (j, _, g) in itertools.combinations(l, 2):
            if h != g:
                par[find(i)] = find(j)
    block = [find(i) for i in range(len(isl))]
    names = defaultdict(set)
    for i, (v, w) in enumerate(isl):
        names[block[i]] |= {sector(u) for u in (v, w) if u not in cut_points}
    assert len(names) == k and sorted(min(z) for z in names.values()) == list(range(k)) and all(len(z) == 1 for z in names.values())   # (B)
    links = defaultdict(int)
    for v in cut_points:
        links[frozenset(min(names[block[i]]) for i, _, _ in at[v])] += 1
    assert dict(links) == {frozenset((i, (i+1) % k)): n for i in range(k)}
    for j in range(1, n+1):                                        # (C), (D) every loop is closed and crosses each cut once
        on = [v for v in at if dist(v, p) == j]
        assert len(on) == 4*(p+2*j-1) == sum(dist(v, p) == dist(w, p) == j for v, w in isl) and sum(v in cut_points for v in on) == k
    ref = [(-1 if v[1] == w[1] else 1)*(-1)**(v[0]+v[1]) for v, w in isl]
    J = couplings(isl, a, b)
    for (i, j), x in J.items():                                    # step 0: +a for collinear and -b for perpendicular pairs
        same = (isl[i][0][1] == isl[i][1][1]) == (isl[j][0][1] == isl[j][1][1])
        assert x*ref[i]*ref[j] == (a if same else -b)
    return sum(x*ref[i]*ref[j] for (i, j), x in J.items())-2*a*n*k


def check_vertex_inequality():
    """inequality (1) for all states of vertices with two, three and four islands; whole-number couplings a < b"""
    for a, b in itertools.combinations(range(1, 30), 2):
        for arm in ('xy', 'xxy', 'xxyy'):
            ij = list(itertools.combinations(range(len(arm)), 2))
            for t in itertools.product([1, -1], repeat=len(arm)):
                col = sum(1-t[i]*t[j] for i, j in ij if arm[i] == arm[j])
                per = sum(1-t[i]*t[j] for i, j in ij if arm[i] != arm[j])
                assert -a*col+b*per >= (b-a)*per


def check_elimination(rng):
    """the counting routine against a full list of all states, for 200 random systems of 3 to 11 spins"""
    for _ in range(200):
        m = int(rng.integers(3, 12))
        J = {q: int(rng.integers(1, 4))*int(rng.choice([-1, 1])) for q in itertools.combinations(range(m), 2) if rng.random() < .4}
        s = np.array(list(itertools.product([1, -1], repeat=m)))
        e = sum((w*s[:, i]*s[:, j] for (i, j), w in J.items()), np.zeros(len(s)))
        val, cnt = np.unique(e, return_counts=True)
        full = [(float(val[i]), int(cnt[i])) if i < len(val) else (np.inf, 0) for i in (0, 1)]
        assert levels(m, J, 0) == full


def dumbbell(l):
    """couplings of islands with charges at both ends, length l in units of the lattice spacing"""
    return 1/(1-l)+1/(1+l)-2, 2**.5*(1/(1-l)+1/(1+l)-2/(1+l*l)**.5)


if __name__ == '__main__':
    rng = np.random.default_rng(1)
    check_vertex_inequality()
    print('inequality (1): ok')
    done = 0
    while done < 1000:
        n, p = int(rng.integers(2, 8)), int(rng.integers(1, 12))
        cuts = [(s, c) for s in 'URDL' for c in range(1, p+1) if rng.random() < .4]
        if len(cuts) >= 3 and not any(s == t and d == c+1 for s, c in cuts for t, d in cuts):
            check_layout(ring(n, p, cuts), n, p, cuts, 1, 3)
            done += 1
    print('layout properties (A)-(D):', done, 'random rings ok')
    check_elimination(rng)
    print('counting routine agrees with full lists of states')

    three = [('U', 1), ('D', 1), ('L', 1)]
    five3 = [('U', 2), ('D', 2), ('L', 2), ('R', 1), ('R', 3)]
    five = [('U', 3), ('D', 3), ('L', 3), ('R', 1), ('R', 5)]
    seven = [('U', 1), ('U', 5), ('D', 3), ('L', 1), ('L', 5), ('R', 1), ('R', 5)]
    nine = [(s, c) for s in 'UL' for c in (1, 3, 5)]+[('D', 3), ('R', 1), ('R', 5)]
    print('\n k  n  p islands |  a      b      tol  | ground states, H-E0 | gap, formula')
    for n, p, cuts in ((2, 1, three), (4, 1, three), (2, 3, five3), (3, 5, five), (4, 5, five), (4, 5, seven), (3, 5, nine)):
        isl = ring(n, p, cuts)
        k = len(cuts)
        for a, b, tol in ((*DIPOLE, TOL), (8, 17, 0), (1, 2*n+2, 0), (1, 20, 0)):
            e0 = check_layout(isl, n, p, cuts, a, b)
            (e, w), (f, _) = levels(len(isl), couplings(isl, a, b), tol)
            gap = min(2*(b-2*a), 4*a*n)
            print('%2d %2d %2d %6d  | %-6.4g %-6.4g %-5g| %3d  %-8.6g      | %.6g, %.6g' % (k, n, p, len(isl), a, b, tol, w, e-e0, f-e, gap))
            assert w == 2*k and abs(e-e0-2*a*n) < 1e-6 and abs(f-e-gap) < 1e-6
    isl = ring(3, 1, three+[('R', 1)])
    (e, w), _ = levels(len(isl), couplings(isl, 8, 17), 0)
    assert w == 2 and e == check_layout(isl, 3, 1, three+[('R', 1)], 8, 17)
    print(' even ring k=4, n=3, p=1:', len(isl), 'islands,', w, 'ground states, H-E0 = 0')

    isl = ring(3, 5, five)
    print('\nfive blocks, n=3, p=5, near the limit b = 2a (whole numbers, tolerance 0):')
    for a, b in ((49, 100), (50, 100), (51, 100), (60, 100)):
        (e, w), _ = levels(len(isl), couplings(isl, a, b), 0)
        print('  a/b = %.2f: %d ground states, H-E0-2an = %g' % (a/b, w, e-check_layout(isl, 3, 5, five, a, b)-6*a))
        assert (w == 10) == (2*a < b)
    lo, hi = .1, .9
    while hi-lo > 1e-12:
        mid = (lo+hi)/2
        lo, hi = (mid, hi) if dumbbell(mid)[0]*2 < dumbbell(mid)[1] else (lo, mid)
    print('dumbbell islands: a/b = 1/2 at length %.7f' % lo)
    for l in (.30, .32, .33, .50):
        a, b = dumbbell(l)
        w = [levels(len(isl), couplings(isl, a, b), tol)[0][1] for tol in (1e-9, TOL, 1e-5)]
        print('  length %.2f: a/b = %.6f, ground states %s (tolerance 1e-9, 1e-7, 1e-5)' % (l, a/b, w))
    print('all checks passed')
