"""Checks of the micromagnetic solver. Run: python tests/test_micromag.py"""
import os
import sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'src'))
import micromag as M


def aharoni(a, b, c):
    """demagnetising factor along c of a prism 2a x 2b x 2c (Aharoni 1998)"""
    r, ab, bc, ac = np.sqrt(a*a+b*b+c*c), np.hypot(a, b), np.hypot(b, c), np.hypot(a, c)
    L = np.log
    return ((b*b-c*c)/(2*b*c)*L((r-a)/(r+a))+(a*a-c*c)/(2*a*c)*L((r-b)/(r+b))+b/(2*c)*L((ab+a)/(ab-a))+a/(2*c)*L((ab+b)/(ab-b))+c/(2*a)*L((bc-b)/(bc+b))
            + c/(2*b)*L((ac-a)/(ac+a))+2*np.arctan(a*b/(c*r))+(a**3+b**3-2*c**3)/(3*a*b*c)+(a*a+b*b-2*c*c)/(3*a*b*c)*r+c/(a*b)*(ac+bc)-(ab**3+bc**3+ac**3)/(3*a*b*c))/np.pi


for n, h in (((16, 16, 16), (1e-9,)*3), ((40, 12, 3), (5e-9, 5e-9, 4e-9)), ((80, 20, 1), (5e-9, 5e-9, 2.5e-9))):
    F = M.Film(np.ones(n), h, 8e5, 1.3e-11)
    s = [i*j for i, j in zip(n, h)]
    for ax in range(3):
        m = np.zeros((3,)+n)
        m[ax] = 1
        e = F.energy_gradient(m)[0]/(.5*M.MU0*8e5**2*np.prod(s))
        o = [s[i] for i in range(3) if i != ax]
        ex = aharoni(o[0]/2, o[1]/2, s[ax]/2)
        print(n, 'axis', ax, 'demagnetising factor %.6f, exact %.6f' % (e, ex))
        assert abs(e-ex) < 2e-4
# gradient against differences
rng = np.random.default_rng(0)
F = M.Film((rng.random((9, 8, 2)) < .8)*1., (4e-9, 5e-9, 3e-9), 8e5, 1.3e-11)
m = rng.normal(size=(3, 9, 8, 2))
m /= np.sqrt((m*m).sum(0))
d = rng.normal(size=m.shape)
e = [F.energy_gradient(m+s*1e-4*d)[0] for s in (1, -1)]
g = (F.energy_gradient(m)[1]*d).sum()
print('gradient', (e[0]-e[1])/2e-4/g)
assert abs((e[0]-e[1])/2e-4/g-1) < 1e-6
# two small islands far apart: point dipoles
L, W, t, r = 60e-9, 30e-9, 5e-9, 600e-9
a, b = M.islands([(0, 0, False), (r, 0, False)], L, W, t, 5e-9, 1)
F = M.Film(a+b, (5e-9, 5e-9, t), 8e5, 1.3e-11)
E = []
for s in (1, -1):
    m = np.zeros((3,)+a.shape)
    m[0] = np.where(b > 0, s, 1)
    E.append(F.energy_gradient(m)[0])
mu = 8e5*a.sum()*25e-18*t
print('far pair: energy over point dipole value %.4f' % ((E[1]-E[0])/2/(1e-7*2*mu**2/r**3)))
assert abs((E[1]-E[0])/2/(1e-7*2*mu**2/r**3)-1) < .02
print('all tests passed')
