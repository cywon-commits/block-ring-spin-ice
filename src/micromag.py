"""Small static micromagnetic solver for islands of a square ice (exchange + dipolar energy, finite differences, FFT). Needs numpy and scipy.
Demagnetising tensor of uniformly magnetised cells: Newell, Williams and Dunlop (1993) formulas near, point dipoles beyond 30 cells.
"""
import itertools
import numpy as np
from scipy import fft

MU0 = 4e-7*np.pi


def _f(x, y, z):
    r = np.sqrt(x*x+y*y+z*z)
    with np.errstate(all='ignore'):
        a = np.where((x*x+z*z) > 0, y/2*(z*z-x*x)*np.arcsinh(y/np.sqrt(x*x+z*z)), 0)
        b = np.where((x*x+y*y) > 0, z/2*(y*y-x*x)*np.arcsinh(z/np.sqrt(x*x+y*y)), 0)
        c = np.where(abs(x)*r > 0, x*y*z*np.arctan(y*z/(x*r)), 0)
    return np.nan_to_num(a)+np.nan_to_num(b)-np.nan_to_num(c)+(2*x*x-y*y-z*z)*r/6


def _g(x, y, z):
    r = np.sqrt(x*x+y*y+z*z)
    with np.errstate(all='ignore'):
        t = [x*y*z*np.arcsinh(z/np.sqrt(x*x+y*y)), y/6*(3*z*z-y*y)*np.arcsinh(x/np.sqrt(y*y+z*z)), x/6*(3*z*z-x*x)*np.arcsinh(y/np.sqrt(x*x+z*z)),
             -z**3/6*np.arctan(x*y/(z*r)), -z*y*y/2*np.arctan(x*z/(y*r)), -z*x*x/2*np.arctan(y*z/(x*r))]
    return sum(np.nan_to_num(q, posinf=0, neginf=0) for q in t)-x*y*r/3


def _newell(fun, x, y, z, h):
    out = 0
    for i, j, k in itertools.product((-1, 0, 1), repeat=3):
        out = out+(-2.)**((i == 0)+(j == 0)+(k == 0))*fun(x+i*h[0], y+j*h[1], z+k*h[2])
    return -out/(4*np.pi*h[0]*h[1]*h[2])


def tensor(x, y, z, h, far=30):
    """N (H = -N M) between cells of size h at distance (x, y, z); returns xx, yy, zz, xy, xz, yz"""
    # _newell(f) carries the sign of the second differences: N_xx = sum(-1)^... f / (4 pi V)
    args = [(_f, (x, y, z), (0, 1, 2)), (_f, (y, x, z), (1, 0, 2)), (_f, (z, y, x), (2, 1, 0)),
            (_g, (x, y, z), (0, 1, 2)), (_g, (x, z, y), (0, 2, 1)), (_g, (y, z, x), (1, 2, 0))]
    r2 = x*x+y*y+z*z
    away = r2 > (far*max(h))**2
    out = []
    v = h[0]*h[1]*h[2]
    with np.errstate(all='ignore'):
        dip = [(1/r2**1.5-3*p*q/r2**2.5)*v/(4*np.pi) if p is q else -3*p*q/r2**2.5*v/(4*np.pi) for p, q in ((x, x), (y, y), (z, z), (x, y), (x, z), (y, z))]
    for (fun, a, o), d in zip(args, dip):
        near = np.zeros(x.shape)
        w = ~away
        near[w] = _newell(fun, a[0][w], a[1][w], a[2][w], [h[i] for i in o])
        near[away] = d[away]
        out.append(near)
    return out


class Film:
    """cells on a grid (nx, ny, nz) of size h (metres); mask: volume fraction of magnetic material in every cell"""

    def __init__(self, mask, h, Ms, A, workers=1):
        self.mask, self.h, self.Ms, self.A, self.w = mask.astype(float), h, Ms, A, workers
        n = mask.shape
        self.s = [fft.next_fast_len(2*i-1, real=True) if i > 1 else 1 for i in n]
        g = [np.where(np.arange(s) < i, np.arange(s), np.arange(s)-s)*float(d) for i, s, d in zip(n, self.s, h)]
        # indices between n and s-n are never used
        x, y, z = np.meshgrid(*g, indexing='ij')
        sc = 1/min(h)
        self.N = [fft.rfftn(q, workers=workers) for q in tensor(x*sc, y*sc, z*sc, [i*sc for i in h])]
        self.V = h[0]*h[1]*h[2]

    def demag(self, m):
        M = [fft.rfftn(m[i]*self.mask, self.s, workers=self.w) for i in range(3)]
        N = self.N
        H = [N[0]*M[0]+N[3]*M[1]+N[4]*M[2], N[3]*M[0]+N[1]*M[1]+N[5]*M[2], N[4]*M[0]+N[5]*M[1]+N[2]*M[2]]
        n = self.mask.shape
        return -np.array([fft.irfftn(q, self.s, workers=self.w)[:n[0], :n[1], :n[2]] for q in H])

    def energy_gradient(self, m):
        """energy in joule and dE/dm (per cell)"""
        H = self.demag(m)
        kd = MU0*self.Ms**2*self.V
        e = -.5*kd*(H*m*self.mask).sum()
        G = -kd*H*self.mask
        for ax in range(3):
            if self.mask.shape[ax] == 1:
                continue
            a = [slice(None)]*3
            b = [slice(None)]*3
            a[ax], b[ax] = slice(1, None), slice(None, -1)
            a, b = tuple(a), tuple(b)
            w = np.minimum(self.mask[a], self.mask[b])*self.A*self.V/self.h[ax]**2
            d = m[(slice(None),)+a]-m[(slice(None),)+b]
            e += (w*d*d).sum()
            G[(slice(None),)+a] += 2*w*d
            G[(slice(None),)+b] -= 2*w*d
        return e, G

    def relax(self, m, tol=1e-5, steps=4000):
        """steepest descent on the sphere with Barzilai-Borwein steps"""
        on = self.mask > 0
        kd = MU0*self.Ms**2*self.V
        m = m/np.sqrt((m*m).sum(0))
        e, G = self.energy_gradient(m)
        g = (G-(G*m).sum(0)*m)*on/kd
        tau, best = .5, e
        for it in range(steps):
            k = m-tau*g
            m2 = k/np.sqrt((k*k).sum(0))
            e2, G = self.energy_gradient(m2)
            g2 = (G-(G*m2).sum(0)*m2)*on/kd
            if e2 > best+abs(best)*1e-4:
                tau /= 4
                continue
            s, y = (m2-m), (g2-g)
            sy = (s*y).sum()
            tau = float(np.clip((s*s).sum()/sy if it % 2 else sy/(y*y).sum(), 1e-3, 50)) if sy > 0 else .5
            m, g, e, best = m2, g2, e2, min(best, e2)
            if np.sqrt((g*g).sum(0)).max() < tol:
                break
        return e, m, it


def stadium(X, Y, cx, cy, L, W, vertical):
    x, y = (Y-cy, X-cx) if vertical else (X-cx, Y-cy)
    d = np.maximum(abs(x)-(L-W)/2, 0)
    return d*d+y*y <= (W/2)**2


def islands(places, L, W, t, cell, nz, sub=5):
    """places: [(x, y, vertical)] in metres -> list of masks (volume fraction per cell) on a common grid"""
    r = L/2+cell
    x0, x1 = min(p[0] for p in places)-r, max(p[0] for p in places)+r
    y0, y1 = min(p[1] for p in places)-r, max(p[1] for p in places)+r
    nx, ny = int(np.ceil((x1-x0)/cell)), int(np.ceil((y1-y0)/cell))
    x = x0+(np.arange(nx*sub)+.5)*cell/sub
    y = y0+(np.arange(ny*sub)+.5)*cell/sub
    X, Y = np.meshgrid(x, y, indexing='ij')
    return [np.repeat(stadium(X, Y, a, b, L, W, v).reshape(nx, sub, ny, sub).mean((1, 3))[:, :, None], nz, 2) for a, b, v in places]
