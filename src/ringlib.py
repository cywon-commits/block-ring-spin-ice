"""Problems, runs and results for the large runs (stage 4 of the plan). Needs numpy, proof_2k_check.py, stage4_expected.py and the
compiled programs ringpt and ringkmc in this folder:   g++ -O3 -march=native -ffast-math ringpt.cpp -o ringpt   (same for ringkmc)

Energy: E = sum over pairs of K s s', collinear neighbours = 2, islands are dumbbells of length l (l = 0: point dipoles).
Inside the programs a spin is x = s * reference, so that a block is uniform in a ground state.
A wall position is a boundary between two neighbouring slices of the ring; the k cuts are k of these boundaries.
"""
import itertools
import os
import subprocess
import tempfile
import numpy as np
import proof_2k_check as C
import stage4_expected as X4

HERE = os.path.dirname(os.path.abspath(__file__))


def host_islands(n, p, t, links):
    """square ice of t loops around the ring, one empty loop between them; links: (side, position) of straight two-island bridges"""
    out = []
    for x in range(-n-t-1, p+n+t+3):
        for y in range(-n-t-1, p+n+t+3):
            for w in ((x+1, y), (x, y+1)):
                a, b = sorted((C.dist((x, y), p), C.dist(w, p)))
                if n+2 <= a and b <= n+1+t:
                    out.append(((x, y), w))
                elif (a, b) in ((n, n+1), (n+1, n+2)):
                    q = {'U': (x == w[0] and y > p, x), 'D': (x == w[0] and w[1] < 1, x), 'R': (y == w[1] and x > p, y), 'L': (y == w[1] and w[0] < 1, y)}
                    if any(ok and (s, c) in links for s, (ok, c) in q.items()):
                        out.append(((x, y), w))
    return out


def problem(k, n, l, mode='all', p=None, cuts=None, host=0, links=()):
    """host: number of loops of the surrounding lattice (0: none)"""
    if cuts is None:
        p, cuts = X4.layout(k)
    ringisl = C.ring(n, p, cuts)
    side = p+2

    def key(v, w):                                     # clockwise position of the island's midpoint
        x, y = (v[0]+w[0])/2, (v[1]+w[1])/2
        if 1 <= x <= p:
            return x if y > p else 2*side+p+1-x
        if 1 <= y <= p:
            return side+p+1-y if x > p else 3*side+y
        return p+1+side*((0 if y > p else 1) if x > p else (3 if y > p else 2))
    ck = {'U': lambda c: c, 'R': lambda c: side+p+1-c, 'D': lambda c: 2*side+p+1-c, 'L': lambda c: 3*side+c}
    order = sorted((ck[s](c), s, c) for s, c in cuts)
    c0, tot = order[0][0], 4*side
    ks = np.array([(key(*i)-c0) % tot for i in ringisl])
    o = np.lexsort(([C.dist(i[0], p) for i in ringisl], ks))
    isl, ks = [ringisl[i] for i in o], ks[o]
    u, first = np.unique(ks, return_index=True)
    sl = np.r_[first, len(isl)]
    cutpos = np.array([q[0]-c0 for q in order])
    cb = np.r_[np.searchsorted(u, cutpos), len(u)]
    assert not np.isin(cutpos, u).any()
    at = C.arms(isl)
    ends = []
    for (pos, s, c) in order:
        for j in (1, n):
            v = {'U': (c, p+j), 'D': (c, 1-j), 'R': (p+j, c), 'L': (1-j, c)}[s]
            q = [i for i, _, _ in at[v]]
            q.sort(key=lambda i: (ks[i]-pos+tot/2) % tot)
            ends += q
    nr = len(isl)
    if host:
        out = host_islands(n, p, host, set(links))
        kh = np.array([(key(*i)-c0) % tot for i in out])
        o = np.argsort(kh, kind='stable')
        isl = isl+[out[i] for i in o]
        hs = nr+np.r_[np.unique(kh[o], return_index=True)[1], len(out)]
    else:
        hs = np.zeros(0, int)
    ref = X4.reference(isl)
    at = C.arms(isl)
    K = X4.all_pairs(isl, l)
    pairs = [tuple(sorted((i[0], j[0]))) for a in at.values() for i, j in itertools.combinations(a, 2)]
    if mode == 'nn':
        m = np.zeros(K.shape, bool)
        for i, j in pairs:
            m[i, j] = m[j, i] = True
        K = K*m
    ix = {q: i for i, q in enumerate(isl)}
    pl = []
    for (x, y), _ in isl:
        q = [ix.get(z) for z in (((x, y), (x+1, y)), ((x, y+1), (x+1, y+1)), ((x, y), (x, y+1)), ((x+1, y), (x+1, y+1)))]
        if None not in q:
            pl.append(tuple(q))
    return dict(k=k, n=n, p=p, l=l, mode=mode, isl=isl, nr=nr, ref=ref, J=K*np.outer(ref, ref), sl=sl, cb=cb, ends=np.array(ends), hs=hs,
                clusters=sorted(set(pairs))+sorted(set(pl)), pos=u, cutpos=cutpos)


def template(q, b, host=1):
    """x of the state with the wall at boundary b"""
    x = np.ones(len(q['isl']), int)*host
    blk = np.repeat(np.arange(q['k']), np.diff(q['cb']))
    s = np.arange(len(q['sl'])-1)
    t = (1-2*((blk-blk[b]) % 2))*np.where(s >= b, 1, -1)
    x[:q['nr']] = np.repeat(t, np.diff(q['sl']))
    return x


def energy(q, x):
    return .5*x@q['J']@x


def _tmp():
    return tempfile.mkdtemp(prefix='ring')


def run_pt(q, T, ns, seed, start='random', burn=.2, every=10, nbin=40, keep=0):
    n, S, k = len(q['isl']), len(q['sl'])-1, q['k']
    d = _tmp()
    nburn = int(ns*burn)
    cl = q['clusters']
    with open(d+'/i', 'wb') as o:
        np.array([n, len(T), ns, nburn, every, nbin, seed, start != 'random', S, k, len(cl), keep, len(q.get('hs', ()))], np.int32).tofile(o)
        np.asarray(T, float).tofile(o)
        q['J'].astype(float).tofile(o)
        for a in (q['sl'], q['cb'], q['ends'], np.r_[0, np.cumsum([len(c) for c in cl])], np.concatenate(cl), q.get('hs', ())):
            np.asarray(a).astype(np.int32).tofile(o)
    subprocess.run([HERE+'/ringpt', d+'/i', d+'/o'], check=True)
    nt = len(T)
    with open(d+'/o', 'rb') as f:
        W, im, nk, _ = np.fromfile(f, np.int32, 4)
        A = np.fromfile(f, float, nt*nbin*W).reshape(nt, nbin, W)
        cnt = np.fromfile(f, float, nbin)
        r = dict(T=np.asarray(T, float), acc=np.fromfile(f, float, nt), trips=np.fromfile(f, np.int64, nt), best=np.fromfile(f, float, 1)[0], bx=np.fromfile(f, np.int8, n))
        r['keep'] = np.fromfile(f, np.int8, nk*n).reshape(nk, n)
        r['wall'] = np.fromfile(f, np.int16, im*nt).reshape(im, nt)
    for z in 'io':
        os.remove(d+'/'+z)
    os.rmdir(d)
    A = A/cnt[None, :, None]
    r.update(E=A[..., 0], E2=A[..., 1], m=A[..., 2:2+k], weak=A[..., 2+k], none=A[..., 3+k], ends=A[..., 4+k:20+k], pos=A[..., 20+k:20+k+S],
             mhost=A[..., 20+k+S], agree=A[..., 21+k+S:])
    return r


def run_kmc(q, T, seed, maxhop=200, maxev=1e8, maxsec=600):
    n, S, k = len(q['isl']), len(q['sl'])-1, q['k']
    d = _tmp()
    with open(d+'/i', 'wb') as o:
        np.array([n, seed, S, k, maxhop, 0], np.int32).tofile(o)
        np.array([T, maxev, maxsec], float).tofile(o)
        q['J'].astype(float).tofile(o)
        for a in (q['sl'], q['cb']):
            np.asarray(a).astype(np.int32).tofile(o)
    subprocess.run([HERE+'/ringkmc', d+'/i', d+'/o'], check=True)
    with open(d+'/o', 'rb') as f:
        t, open_, none, ev, E, nh = np.fromfile(f, float, 6)
        r = dict(T=T, time=t, open=open_, none=none/t, events=ev, E=E, occ=np.fromfile(f, float, S)/t, hop=np.fromfile(f, float, int(nh)), to=np.fromfile(f, np.int32, int(nh)))
    for z in 'io':
        os.remove(d+'/'+z)
    os.rmdir(d)
    return r


def temperatures(q, seed=1, lo=.05, hi=14., acc=2.2, ratio=1.45, ns=3000):
    """grid with (1/T1-1/T2)(E2-E1) near acc between neighbours (about 30 % accepted exchanges), from a short run"""
    T = np.geomspace(lo, hi, 40)
    r = run_pt(q, T, ns, seed, 'ordered', every=5)
    E = np.maximum.accumulate(r['E'].mean(1))
    f = np.linspace(np.log(lo), np.log(hi), 4001)
    e = np.interp(f, np.log(T), E)
    out = [0]
    while out[-1] < 4000:
        i = out[-1]
        j = np.arange(i+1, 4001)
        ok = ((np.exp(-f[i])-np.exp(-f[j]))*(e[j]-e[i]) <= acc) & (f[j]-f[i] <= np.log(ratio))
        out.append(j[ok].max() if ok.any() else i+1)
    return np.exp(f[out])
