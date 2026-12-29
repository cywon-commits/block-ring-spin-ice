# Block rings in square ice: predictions (stage 2) and their exact checks (2026-12-29).
# Needs block_ring_symmetry.py (same folder), nested_rings.py and its helpers (../gf-design-rules), numpy, scipy.
#
# Proof used here. a = collinear (180 deg) and b = perpendicular (90 deg) coupling, s = spin relative to the ordered state, 0<a<b.
#  1. The cost of any vertex above its ordered state is >= (b-a)*sum(1-s*s') over its perpendicular pairs (b for a two-armed corner).
#  2. So the energy above "everything satisfied" is >= that of a ferromagnet with bonds b-a inside the blocks and links a across the cuts.
#  3. In every closed loop with an odd number of cut crossings at least one bond is broken. If such loops can be packed so that every seam of
#     n links carries n loops of weight a and no inner bond carries more than f*(b-a) with f<1, the energy is >= 2*a*n per odd ring, and no inner
#     bond is broken in a ground state. The rigid block states reach the bound, so they are all the ground states: W = 2*product(k).
#  4. One loop per row or column is always enough: it passes a vertex over its perpendicular arms and loads them by a (one arm) or a/2 (two).
#     Hence f = a/(b-a) < 1, i.e. a < b/2, for blocks of any size that hold n disjoint straight or L-shaped rows.
#  5. For a > b/2 the edge island of the broken seam gains 4a-2b by flipping, so the condition is sharp.
import os, sys, itertools, numpy as np
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, '..', 'gf-design-rules')]
import block_ring_symmetry as S
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, hstack, block_diag, identity
A, B = S.J180, S.J90

def vertex_bound():
    """smallest value of (vertex cost - bound) over all states of 4- and 3-armed vertices for random 0<a<b=1"""
    rng = np.random.default_rng(0); w = 9
    for _ in range(500):
        a = rng.uniform(0, 1)
        for arm in ('xxyy', 'xxy'):
            ij = list(itertools.combinations(range(len(arm)), 2)); r = [1 if d == 'x' else -1 for d in arm]
            e = lambda q: sum((a if arm[i] == arm[j] else 1)*q[i]*q[j] for i, j in ij)
            for s in itertools.product([1, -1], repeat=len(arm)):
                w = min(w, e([x*y for x, y in zip(r, s)])-e(r)-sum((1-a)*(1-s[i]*s[j]) for i, j in ij if arm[i] != arm[j]))
    return w
def seams(E):
    lab, _ = S.blocks(E); d = defaultdict(list)
    for v, l in S.arms(E).items():
        if len(l) == 2 and l[0][2] == l[1][2]:
            x, y = l[0][0], l[1][0]
            if lab[x] > lab[y]: x, y = y, x
            d[(int(lab[x]), int(lab[y]))].append((x, y))
    return dict(d)
def load(E, opened, a=A, b=B):
    """smallest f of the packing (linear program). opened: one seam per odd ring; each of its links is closed by one loop of weight a"""
    n = len(E); bonds = []; cap = []; links = []
    for v, l in S.arms(E).items():
        if len(l) == 2 and l[0][2] == l[1][2]: links.append((l[0][0], l[1][0])); continue
        for (x, _, dx), (y, _, dy) in itertools.combinations(l, 2):
            if dx != dy: bonds.append((x, y)); cap.append(b if len(l) == 2 else b-a)
    com = [p for sm in opened for p in sm]; op = {frozenset(p) for p in com}; e = np.array(bonds+links); m = len(e); nb = len(bonds); K = len(com)
    D = coo_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[e[:, 0], e[:, 1]], np.r_[np.arange(m), np.arange(m)])), shape=(n, m))
    Aeq = hstack([block_diag([hstack([D, -D])]*K), coo_matrix((n*K, 1))]).tocsr(); beq = np.zeros(n*K)
    for k, (i, j) in enumerate(com): beq[k*n+i] = a; beq[k*n+j] = -a
    I = identity(m); Aub = hstack([hstack([hstack([I, I])]*K), coo_matrix(np.r_[-np.array(cap), np.zeros(m-nb)][:, None])]).tocsr()
    bub = np.r_[np.zeros(nb), [0. if frozenset(t) in op else a for t in links]]; c = np.zeros(Aeq.shape[1]); c[-1] = 1
    r = linprog(c, A_ub=Aub, b_ub=bub, A_eq=Aeq, b_eq=beq, method='highs'); assert r.status == 0; return r.fun
def nested(c0, ts, ns):
    import nested_rings as NR
    P, Ed = NR.nested(c0, ts, ns); out = []
    for i, j in Ed:
        p, q = sorted((tuple(int(x) for x in P[i]), tuple(int(x) for x in P[j]))); out.append((p, q, 'x' if p[1] == q[1] else 'y'))
    return out
def frame_seams(E):
    """the seam between the two halves of every frame (one per level)"""
    lab, _ = S.blocks(E); P = np.array([p+q for p, q, d in E], float).reshape(-1, 2, 2).mean(1); c = (P.max(0)+P.min(0))/2
    r = [np.abs(P[lab == k]-c).max() for k in range(lab.max()+1)]; return [v for (x, y), v in seams(E).items() if abs(r[x]-r[y]) < 1]
def below_design(E, ns):
    """designed energy (one broken seam per level) minus exact ground energy, and the exact count"""
    lab, cnt = S.blocks(E); r = S.ref(E); C = S.pairs(E); g = S.count(len(E), C)
    if g is None: return None
    return round(sum(w*r[i]*r[j] for (i, j), w in C.items() if lab[i] == lab[j])-A*sum(cnt.values())+2*A*sum(ns)-g[0], 3), int(g[1])
def levels(E):
    """point dipoles, all pairs: energy of the block state with each seam broken, from the block-block sums K; keys are seam centres"""
    lab, cnt = S.blocks(E); r = S.ref(E); nb = lab.max()+1; R = np.zeros((nb, len(E))); R[lab, np.arange(len(E))] = r; K = R@S.dipole(E)@R.T
    P = np.array([p+q for p, q, d in E], float).reshape(-1, 2, 2).mean(1); c = (P.max(0)+P.min(0))/2; sm = seams(E); out = {}
    for z in itertools.product([1, -1], repeat=nb-1):
        z = np.array((1,)+z); br = [u for u in cnt if z[u[0]] == z[u[1]]]
        if len(br) == 1: out[tuple(float(t) for t in np.round(P[np.array(sm[br[0]]).ravel()].mean(0)-c, 1))] = float(np.sum(np.triu(K, 1)*np.outer(z, z)))
    e0 = min(out.values()); return {k: round(v-e0, 4) for k, v in out.items()}
def seam_energy(m, L=16, drop=0):
    """2K of one cut crossed by m islands between two blocks L wide; drop>0: at one end of the cut the right block goes on that many rows (hole corner)"""
    rem = lambda p, q: p[0] == L == q[0] or (drop > 0 and any(v[1] < drop and v[0] <= L for v in (p, q)))
    E = S.grid(2*L, m-1+drop, rem); x = np.array([(p[0]+q[0])/2 for p, q, d in E]) < L; r = S.ref(E); return 2*float(r[x]@S.dipole(E)[np.ix_(x, ~x)]@r[~x])

if __name__ == '__main__':
    assert vertex_bound() > -1e-9
    five = lambda a, o=0: [('U', a//2), ('D', a//2), ('L', a//2), ('R', o), ('R', a-1-o)]
    seven = lambda a, o=0: [('U', o), ('U', a-1-o), ('D', a//2), ('L', o), ('L', a-1-o), ('R', o), ('R', a-1-o)]
    one = lambda E, **k: load(E, [list(seams(E).values())[0]], **k)
    print('a/(b-a) = %.4f' % (A/(B-A)))
    for tag, E, w in (('3-ring', S.ring(3, 3, S.THREE), 6), ('5-ring', S.ring(4, 5, five(5)), 10), ('7-ring', S.ring(5, 9, seven(9)), 14), ('5-ring, cuts off the hole corners', S.ring(4, 9, five(9, 1)), 10), ('7-ring, cuts off the hole corners', S.ring(5, 13, seven(13, 3)), 14)):
        f = one(E); print(tag, len(E), 'islands, f = %.4f, W =' % f, S.W(E)); assert abs(f-A/(B-A)) < 1e-4 and S.W(E) == w
    for x in (0.9, 1.06, 1.07): print('5-ring, a x %.2f: f = %.4f' % (x, one(S.ring(4, 5, five(5)), a=A*x)))
    print('thin block (T-cut): 6 states if h > 1/2 + a*n/(2(b-a)), else 8*2^(h-1)')
    for n in (2, 3, 4, 5):
        for h in (1, 2, 3, 4): assert S.W(S.tcut(n, h)) == (6 if h > .5+A*n/(2*(B-A)) else 8*2**(h-1))
    print('nested: the half frame shared by levels 1 and 2 needs 4(b-a)(t-1) > 3*a*n')
    for c0, ts, ns in ((2, [3, 3], [2, 2]), (2, [2, 3], [2, 2]), (2, [3, 2], [2, 2]), (2, [2, 2], [2, 2]), (3, [3, 3], [4, 4]), (3, [4, 3], [4, 4]), (2, [3]*3, [2]*3), (2, [3]*4, [2]*4)):
        E = nested(c0, ts, ns); f = load(E, frame_seams(E)); gain, w = below_design(E, ns); short = 3*A*ns[0]-4*(B-A)*(ts[0]-1)
        print(' thickness', ts, 'links', ns, len(E), 'islands, f = %.3f, W = %d, energy below design %.3f, predicted %.3f' % (f, w, gain, max(short, 0)))
        assert abs(gain-max(short, 0)) < 2e-3 and w == (2 if short > 0 else 2*3**len(ts)) and (f < 1) == (short < 0)
    print('long range: 2K of a cut = 3.94 per link + end terms; extra energy of a cut that ends at a hole corner:')
    print(' links -> plain cut, hole corner minus plain:', {m: (round(seam_energy(m), 4), round(seam_energy(m, drop=14)-seam_energy(m), 4)) for m in (4, 5, 8, 12)})
    for tag, E in (('5-ring', S.ring(4, 5, five(5))), ('5-ring, wider', S.ring(8, 9, five(9))), ('7-ring', S.ring(5, 13, seven(13))), ('5-ring, cuts moved', S.ring(4, 9, five(9, 1))), ('7-ring, cuts moved', S.ring(5, 13, seven(13, 3)))):
        print(' ', tag, len(E), sorted(levels(E).values()))
    print('all checks passed')
