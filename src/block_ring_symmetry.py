# Block rings in square ice: exact checks behind the symmetry table (2026-12-29).
# Written independently of block_rings.py / gs.cpp. Islands = edges of the square lattice, unit length.
# s=+1 means pointing +x or +y. Vertex-sharing pairs only: with s_out = spin counted outward from the vertex,
# E = J180*s_out*s_out' for collinear arms and J90*s_out*s_out' for perpendicular arms (point dipoles: 2 and 4.2426).
import numpy as np, itertools
from collections import defaultdict
J180, J90 = 2.0, 1.5/0.5**1.5

def grid(W, H, rem=lambda p, q: False, px=0):
    """vertices x=0..W, y=0..H; px>0: periodic in x with circumference px"""
    E = []
    for x in range(W+1):
        for y in range(H+1):
            if px or x < W:
                p, q = (x, y), (x+1, y)
                if not rem(p, q): E.append((p, ((x+1) % px, y) if px else q, 'x'))
            if y < H and not rem((x, y), (x, y+1)): E.append(((x, y), (x, y+1), 'y'))
    return E
def tcut(n, h):
    return grid(2*n, n+h, lambda a, b: (a[1] == n and b[1] == n) or (a[0] == n and b[0] == n and b[1] <= n))
def ring(m, a, cuts, drop=()):
    L = 2*m+a-1; h0 = m; h1 = m+a-1
    hole = lambda p: h0 <= p[0] <= h1 and h0 <= p[1] <= h1
    def on(p, q):
        for d, c in cuts:
            c += h0
            if d in 'UD' and p[0] == c == q[0] and ((p[1] > h1) if d == 'U' else (q[1] < h0)): return True
            if d in 'RL' and p[1] == c == q[1] and ((p[0] > h1) if d == 'R' else (q[0] < h0)): return True
        return False
    return grid(L, L, lambda p, q: hole(p) or hole(q) or on(p, q) or (p, q) in drop)
def cylinder(L, H, cols):
    return grid(L-1, H, lambda p, q: p[0] == q[0] and p[0] in cols, px=L)
FIVE = lambda a: [('U', a//2), ('D', a//2), ('L', a//2), ('R', 0), ('R', a-1)]
THREE = [('U', 1), ('D', 1), ('L', 1)]
SEVEN = [('U', 0), ('U', 8), ('D', 4), ('L', 0), ('L', 8), ('R', 0), ('R', 8)]

def arms(E):
    at = defaultdict(list)
    for k, (p, q, d) in enumerate(E): at[p].append((k, 1, d)); at[q].append((k, -1, d))
    return at
def pairs(E):
    C = defaultdict(float)
    for v, l in arms(E).items():
        for (a, sa, da), (b, sb, db) in itertools.combinations(l, 2): C[(min(a, b), max(a, b))] += (J180 if da == db else J90)*sa*sb
    return dict(C)

def count(n, C, fix={}, tol=1e-6):
    """exact ground energy and number of ground states by variable elimination (min-degree order)"""
    F = [((a, b), np.array([[w, -w], [-w, w]]), np.ones((2, 2))) for (a, b), w in C.items()]
    for k, s in fix.items(): e = np.array([0., np.inf]) if s > 0 else np.array([np.inf, 0.]); F.append(((k,), e, np.ones(2)))
    nb = defaultdict(set); of = defaultdict(set); fac = dict(enumerate(F)); nid = len(F)
    for i, (v, _, _) in fac.items():
        for x in v: of[x].add(i); nb[x] |= set(v)-{x}
    left = set(range(n)); E0 = 0.; W = 1.; wid = 0
    while left:
        x = min(left, key=lambda z: (len(nb[z]), z)); left.discard(x); vs = [x]+sorted(nb[x]); wid = max(wid, len(vs))
        if len(vs) > 24: return None
        e = np.zeros((2,)*len(vs)); c = np.ones((2,)*len(vs))
        for i in list(of[x]):
            v, fe, fc = fac.pop(i); o = sorted(range(len(v)), key=lambda t: vs.index(v[t])); sh = [2 if z in v else 1 for z in vs]
            e = e+fe.transpose(o).reshape(sh); c = c*fc.transpose(o).reshape(sh)
            for z in v: of[z].discard(i)
        m = e.min(0); w = ((e <= m+tol)*c).sum(0)
        for z in vs[1:]: nb[z] |= set(vs[1:]); nb[z] -= {x, z}
        if len(vs) == 1: E0 += float(m); W *= float(w)
        else:
            fac[nid] = (tuple(vs[1:]), m, w)
            for z in vs[1:]: of[z].add(nid)
            nid += 1
    return round(E0, 6), W, wid

def ref(E):
    """one of the two ordered states of the uncut square ice"""
    return np.array([(-1 if d == 'x' else 1)*(-1)**(p[0]+p[1]) for p, q, d in E])
def blocks(E):
    """islands joined through any vertex except a two-armed collinear one; returns labels and seam link counts"""
    par = list(range(len(E)))
    def f(x):
        while par[x] != x: x = par[x]
        return x
    seam = []
    for v, l in arms(E).items():
        if len(l) == 2 and l[0][2] == l[1][2]: seam.append((l[0][0], l[1][0])); continue
        for t in l[1:]: par[f(t[0])] = f(l[0][0])
    r = [f(x) for x in range(len(E))]; u = {z: i for i, z in enumerate(sorted(set(r)))}; lab = np.array([u[z] for z in r])
    cnt = defaultdict(int)
    for a, b in seam: cnt[tuple(sorted((int(lab[a]), int(lab[b]))))] += 1
    return lab, dict(cnt)
def energy(C, s): return sum(w*s[a]*s[b] for (a, b), w in C.items())
def dipole(E):
    mid = np.array([[(p[0]+q[0])/2, (p[1]+q[1])/2] for p, q, d in E]); m = np.array([[1., 0] if d == 'x' else [0, 1.] for p, q, d in E])
    r = mid[None]-mid[:, None]; d = np.hypot(r[..., 0], r[..., 1]); np.fill_diagonal(d, 1); r = r/d[..., None]
    M = (m@m.T-3*np.einsum('ijk,ik->ij', r, m)*np.einsum('ijk,jk->ij', r, m))/d**3; np.fill_diagonal(M, 0); return M
def spacegroup(E):
    """elements of the square's point group (about the layout's centre) that map the set of islands onto itself"""
    P = np.array([p+q for p, q, d in E], float).reshape(-1, 2, 2); c = (P.reshape(-1, 2).min(0)+P.reshape(-1, 2).max(0))/2; P = P-c
    key = lambda A: {tuple(sorted(tuple(np.round(z, 3)+0.) for z in e)) for e in A}
    G = {'E': [[1, 0], [0, 1]], 'C4': [[0, -1], [1, 0]], 'C2': [[-1, 0], [0, -1]], 'C4^3': [[0, 1], [-1, 0]], 'm(x->-x)': [[-1, 0], [0, 1]], 'm(y->-y)': [[1, 0], [0, -1]], 'm(diag)': [[0, 1], [1, 0]], 'm(anti)': [[0, -1], [-1, 0]]}
    K = key(P); return [g for g, R in G.items() if key(P@np.array(R).T) == K]

def W(E, fix={}):
    r = count(len(E), pairs(E), fix); return None if r is None else int(r[1])
if __name__ == '__main__':
    up = ((6, 10), (7, 10)); dn = ((6, 1), (7, 1)); five = lambda *d: ring(4, 5, FIVE(5), set(d))
    # numbers of ground states quoted in the symmetry table
    assert [W(tcut(3, 3)), W(ring(3, 3, THREE)), W(five()), W(ring(5, 9, SEVEN))] == [6, 6, 10, 14]
    assert W(ring(4, 3, THREE+[('R', 1)])) == 2
    assert [W(five(up)), W(five(up, dn))] == [2, 4]                      # 2 x number of seams with the fewest links
    assert W(five(), {0: 1}) == 5                                        # one island held fixed
    assert [W(cylinder(9, h, ())) for h in (1, 2, 3, 4)] == [72, 144, 288, 576]      # wandering wall: 36*2^h
    assert [W(cylinder(9, h, (0, 4))) for h in (1, 2, 3, 4)] == [4]*4                # wall tied to two cuts
    for L, cols in ((9, (0, 3, 6)), (12, (0, 4, 8)), (8, (0, 4)), (10, (0, 2, 4, 6, 8)), (12, (0, 3, 6, 9)), (13, (0, 3, 6, 9))):
        k = len(cols); assert W(cylinder(L, 3, cols)) == (2*k if (L-k) % 2 else 2)
    assert [W(tcut(4, h)) for h in (1, 2, 3, 4)] == [8, 16, 6, 6]        # thin blocks break
    # long-range point dipoles: levels of the 2k states, and the mirror that pairs them
    for tag, E in (('T-cut n4', tcut(4, 4)), ('3-ring', ring(3, 3, THREE)), ('5-ring', five()), ('7-ring', ring(5, 9, SEVEN))):
        lab, cnt = blocks(E); ed = list(cnt); r = ref(E); M = dipole(E); lv = defaultdict(int)
        for b in itertools.product([1, -1], repeat=lab.max()+1):
            if sum(b[x] == b[y] for x, y in ed) == 1: s = r*np.array(b)[lab]; lv[round(float(.5*s@M@s), 5)] += 1
        e0 = min(lv); print(tag, spacegroup(E), [(round(e-e0, 5), n) for e, n in sorted(lv.items())])
    print('all checks passed')
