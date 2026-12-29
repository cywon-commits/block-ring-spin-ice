"""Checks of the ground states of a block ring for every coupling ratio r = a/b < 1. Needs numpy and proof_2k_check.py.
Run: python phases_check.py [number of random layouts]       (a few minutes for 100)

n loops, hole width p, k cuts (k odd), h_i = number of neighbours of cut i on the hole side that are not corners (0, 1 or 2).
Formulas (energies above E0; M = 4p-k):
  r < 1/2                2k                            2an
  r = 1/2, n >= 3        6 sum(1+h_i)                  2an
  1/2 < r < 2/3, n >= 3  4 sum(h_i)                    L = 2a(n-2)+4(b-a)                                      for p >= 2
                         12, 12+2^(n+1) or 2^(n+1)     L+min{dB, (n-2)dI},   dB = 2(2a-b), dI = 2(2b-3a)       for p = 1 (then k = 3)
                         for r below, at or above (2n-3)/(3n-4)
  r = 2/3, n >= 3        paths(...) below              4(b-a)(n-1)
  2/3 < r < 1, n >= 3    2^(n+1) M                     4(b-a)(n-1)
  n = 2: r = 1/2         2(4M+3k+sum h_i)              4a
  n = 2: 1/2 < r < 1     8M                            4(b-a)
Gap between the two lowest energies:
  r < 1/2                min{2(b-2a), 4an}
  r = 1/2                b
  1/2 < r < 2/3, n >= 3  min{dB, dI} for p >= 2; for p = 1 the distance between the two lowest different values of dB, (n-2)dI, min{2dB, dB+dI}
  r = 2/3, n >= 3        2b/3
  2/3 < r < 1, n >= 3    min{2(3a-2b), 2(b-a)} for p >= 2, 2(b-a) for p = 1
  n = 2: 1/2 < r < 1     min{2(2a-b), 2(b-a)}
The random layouts leave out p = 1 with n >= 3; that case has one layout for each n and is checked separately for n = 3 to 6.
All couplings here are whole numbers, so energies are exact and compared with tolerance 0. Numbers of states are kept in double
precision; that is exact while every intermediate number is below 2^53, which proof_2k_check.py asserts.
"""
import itertools
import sys
from fractions import Fraction
import numpy as np
import proof_2k_check as C


def paths(n, p, cuts, with_cuts):
    """number of walls from the hole to the outside, counted layer by layer. A gap lies between neighbouring ordinary columns of one side.
    The first loop breaks at an ordinary column 1..p and leaves the wall in the gap left or right of it; a middle loop breaks at one of the two
    columns beside the gap, which moves the wall to the gap beyond, or (with_cuts) at a cut inside the gap; the last loop breaks beside the gap."""
    tot = 0
    for s in 'URDL':
        cs = {c for t, c in cuts if t == s}
        col = [x for x in range(-n-1, p+n+3) if x not in cs]
        w = np.zeros(len(col)-1, object)                           # w[g]: gap between col[g] and col[g+1]; whole numbers of any size
        for g, x in enumerate(col):
            if 1 <= x <= p:
                w[g-1] += 1
                w[g] += 1
        cut = np.array([col[g+1]-col[g] == 2 for g in range(len(w))])
        for _ in range(n-2):
            v = np.zeros_like(w)
            v[1:] += w[:-1]
            v[:-1] += w[1:]
            w = v+w*cut*with_cuts
        tot += 2*w.sum()
    return 2*int(tot)


def formula(n, p, cuts, a, b):
    k, M = len(cuts), 4*p-len(cuts)
    h = sum((c > 1)+(c < p) for _, c in cuts)
    if 2*a < b:
        return 2*k, 2*a*n
    if n == 2:
        return (2*(4*M+3*k+h), 4*a) if 2*a == b else (8*M, 4*(b-a))
    if 2*a == b:
        return 6*(k+h), 2*a*n
    if 3*a < 2*b:
        low = 2*a*(n-2)+4*(b-a)
        if p > 1:
            return 4*h, low
        on_cut, inside = 2*(2*a-b), (n-2)*2*(2*b-3*a)
        return 12*(on_cut <= inside)+2**(n+1)*(inside <= on_cut), low+min(on_cut, inside)
    if 3*a == 2*b:
        return paths(n, p, cuts, 1), 4*(b-a)*(n-1)
    assert paths(n, p, cuts, 0) == 2**(n+1)*M
    return 2**(n+1)*M, 4*(b-a)*(n-1)


def gap(n, p, a, b):
    """energy of the first excited level above the ground state, for every a < b"""
    if 2*a < b:
        return min(2*(b-2*a), 4*a*n)
    on_cut, corner = 2*(2*a-b), 2*(b-a)
    if 2*a == b:
        return b                                               # every vertex energy is a multiple of b
    if n == 2:
        return min(on_cut, corner)
    if 3*a < 2*b:
        inside = 2*(2*b-3*a)
        if p > 1:
            return min(on_cut, inside)
        e = sorted({on_cut, (n-2)*inside, min(2*on_cut, on_cut+inside)})
        return e[1]-e[0]
    if 3*a == 2*b or p == 1:
        return corner                                          # at r = 2/3 every vertex energy is a multiple of 2(b-a) = 2b/3
    return min(2*(3*a-2*b), corner)


def vertex_table():
    """all energies (x, y) = x a + y b of one vertex above its ordered state, for equal and for different signs of the two loop islands"""
    out = {}
    for name, arms, loop in (('two arms, corner', 'ES', 'ES'), ('three arms, side', 'ENW', 'EW'), ('four arms, side', 'ENWS', 'EW'), ('four arms, corner', 'ENWS', 'ES')):
        for x in itertools.product((1, -1), repeat=len(arms)):
            s, d = dict(zip(arms, x)), [0, 0]
            for i, j in itertools.combinations(arms, 2):
                line = {i, j} in ({'E', 'W'}, {'N', 'S'})
                d[not line] += (-1 if line else 1)*(1-s[i]*s[j])
            out.setdefault((name, 'equal' if s[loop[0]] == s[loop[1]] else 'broken'), set()).add(tuple(d))
    return out


if __name__ == '__main__':
    table = vertex_table()
    assert table == {('two arms, corner', 'equal'): {(0, 0)}, ('two arms, corner', 'broken'): {(0, 2)},
                     ('three arms, side', 'equal'): {(0, 0), (0, 4)}, ('three arms, side', 'broken'): {(-2, 2)},
                     ('four arms, side', 'equal'): {(0, 0), (-2, 4), (0, 8)}, ('four arms, side', 'broken'): {(-4, 4), (-2, 4)},
                     ('four arms, corner', 'equal'): {(0, 0), (-2, 4), (-4, 4)}, ('four arms, corner', 'broken'): {(-4, 4), (-2, 4), (0, 8)}}
    print('vertex energies as in the table of the proof')
    print('p = 1, k = 3:   n, r | states, energy above E0, gap   (b scaled to 1)')
    for n in (3, 4, 5, 6):
        cuts = [('U', 1), ('D', 1), ('L', 1)]
        isl = C.ring(n, 1, cuts)
        rc = Fraction(2*n-3, 3*n-4)
        for r in sorted({Fraction(49, 100), Fraction(1, 2), Fraction(51, 100), Fraction(11, 20), Fraction(3, 5), rc, Fraction(13, 20), Fraction(66, 100), Fraction(2, 3), Fraction(7, 10), Fraction(9, 10)}):
            a, b = 2*r.numerator, 2*r.denominator
            e0 = C.check_layout(isl, n, 1, cuts, a, b)
            (e, w), (f, _) = C.levels(len(isl), C.couplings(isl, a, b), 0)
            assert (w, e-e0) == formula(n, 1, cuts, a, b)
            assert f-e == gap(n, 1, a, b)
            print('  %d %5s%s | %d, %.4f, %.4f' % (n, r, ' = rc' if r == rc else '     ', w, (e-e0)/b, (f-e)/b), flush=True)
    rng = np.random.default_rng(7)
    want = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    done = 0
    print(' k n p  q | states at r = 0.49, 1/2, 0.51, 0.60, 0.66, 2/3, 0.70, 3/4, 0.95')
    while done < want:
        n = int(rng.choice([2, 3, 4], p=[.25, .5, .25]))
        p = int(rng.integers(1 if n == 2 else 2, 8 if n < 4 else 6))
        cuts = [(s, c) for s in 'URDL' for c in range(1, p+1) if rng.random() < .3]
        if len(cuts) % 2 == 0 or len(cuts) < 3 or any(s == t and d == c+1 for s, c in cuts for t, d in cuts):
            continue
        isl = C.ring(n, p, cuts)
        out = []
        for a, b in ((49, 100), (1, 2), (51, 100), (60, 100), (66, 100), (2, 3), (70, 100), (3, 4), (95, 100)):
            e0 = C.check_layout(isl, n, p, cuts, a, b)
            (e, w), (f, _) = C.levels(len(isl), C.couplings(isl, a, b), 0)
            assert (w, e-e0) == formula(n, p, cuts, a, b), (n, p, cuts, a, b, w, e-e0, formula(n, p, cuts, a, b))
            assert f-e == gap(n, p, a, b), (n, p, cuts, a, b, f-e, gap(n, p, a, b))
            out.append(w)
        print('%2d %d %d %2d |' % (len(cuts), n, p, sum((c in (1, p)) for _, c in cuts)), out, flush=True)
        done += 1
    print('all checks passed:', done, 'random layouts')
