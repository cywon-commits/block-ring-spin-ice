"""Figure 2 of the paper: the degeneracy rests on equal numbers of islands per cut, not on symmetry. Run: python scripts/paper_fig2.py
Reads data/paper_weak_cuts.csv, data/paper_levels.csv (from scripts/paper_counts.py) and data/equilibrium.csv."""
from paper_style import *
import proof_2k_check as C
from paper_counts import SKEW, crossing
from stage4_expected import blocks

n, p, cuts = SKEW
isl = C.ring(n, p, cuts)
g, ends = blocks(isl), crossing(isl, cuts, p)
fig = plt.figure(figsize=(7, 4.2))
ax = fig.add_axes([.0, .0, .5, .95])
TONE = ['#1F6BAE', '#C4511B', '#4F4F4F', '#3B8EA5', '#A9762B']
for i, (v, w) in enumerate(isl):
    m, d = (np.array(v)+w)/2, (np.array(w)-v)*.33
    x = np.array([m-d, m+d]).T
    ax.plot(*x, color=TONE[g[i] % 5], lw=1.7, solid_capstyle='round', zorder=2)
    if (v, w) in ends:
        ax.plot(*x, color='k', lw=1.7, solid_capstyle='round', zorder=3)
        ax.plot(*m, 'o', ms=9, mfc='none', mec='k', mew=.8, zorder=4)
size = np.bincount(g)
for b in range(5):                                                 # number of islands beside each block
    q = np.array([(np.array(v)+w)/2 for i, (v, w) in enumerate(isl) if g[i] == b])
    u = q.mean(0)-(p+1)/2
    side = np.argmax(abs(u))
    xy = np.array([(p+1)/2, (p+1)/2])
    xy[side] += np.sign(u[side])*(p/2-.9)
    xy[1-side] = np.clip(q.mean(0)[1-side], 1.6, p-.6)
    ax.text(*xy, str(size[b]), color=TONE[b], ha='center', va='center', fontsize=9, weight='bold')
ax.text((p+1)/2, (p+1)/2, 'islands\nin each block', color=GREY, ha='center', va='center', fontsize=8)
ax.set(xlim=(-n-.3, p+n+1.3), ylim=(-n-.3, p+n+1.3), aspect='equal')
ax.axis('off')
fig.text(.01, .925, '(a)', fontsize=10, weight='bold', va='bottom')

W = table('paper_weak_cuts.csv')
b = fig.add_axes([.575, .6, .165, .32])
b.plot([.6, 5.4], [1.2, 10.8], color='.6', lw=1, zorder=1)
for m in range(6):
    s = {r['states'] for r in pick(W, short_cuts=m)}
    assert len(s) == 1 and s == {2*m if m else 10}
    b.plot(m, s.pop(), 'o', color=CUT, mfc=CUT if m else 'w', ms=5, zorder=3)
b.set(xlim=(-.4, 5.5), ylim=(0, 11.5), xticks=range(6), yticks=(0, 5, 10), xlabel='cuts one island short, $m$', ylabel='ground states')
b.text(3.4, 5.1, '$2m$', ha='left')
letter(b, 'b', -.24, 1.0)

L = table('paper_levels.csv')
c = fig.add_axes([.83, .6, .16, .32])
for x, t in ((0, 'k=5'), (1, 'k=5, no symmetry')):
    e = col(pick(L, layout=t, l=0), 'energy')/2*1000
    groups = []
    for v in e:
        if groups and v-groups[-1][0] < 1e-4:
            groups[-1][1] += 1
        else:
            groups.append([v, 1])
    for i, (v, w) in enumerate(groups):
        c.plot([x-.22, x+.22], [v, v], color=CUT if x == 0 else IN, lw=1.6)
        c.text(x+(.27 if i % 2 == 0 else -.27), v, '%d' % w, va='center', ha='right' if i % 2 else 'left', fontsize=8)
c.set(xlim=(-.5, 1.5), ylim=(-.25, 4), ylabel='energy / $10^{-3}a$', yticks=(0, 1, 2, 3, 4))
c.set_xticks([0, 1], ['one\nmirror', 'no\nsymmetry'])
c.tick_params(axis='x', length=0)
letter(c, 'c', -.26, 1.0)

E = table('equilibrium.csv')
d = fig.add_axes([.575, .115, .415, .32])
for m, k, a in (('all', IN, .22), ('mid', CUT, .45)):
    r = [x for x in pick(E, k=5, n=5, l=.65, model=m) if .045 < x['T'] < 3]
    T = col(r, 'T')/2
    d.fill_between(T, col(r, 'cut_min'), col(r, 'cut_max'), color=k, alpha=a, lw=0)
    for z in ('cut_min', 'cut_max'):
        d.plot(T, col(r, z), color=k, lw=1.2, ls='--' if m == 'all' else '-')
d.axhline(1, color='k', lw=.7, ls=':')
d.set(xscale='log', xlim=(.0245, 1.45), ylim=(0, 2.6), xlabel='temperature $k_BT/a$', ylabel='5 × probability\nof a cut')
d.set_xticks([.03, .1, .3, 1], ['0.03', '0.1', '0.3', '1'])
d.minorticks_off()
d.text(.085, 1.95, 'two cuts one island away\nfrom a hole corner', color=IN, fontsize=8, va='center')
d.text(.12, .42, 'all cuts at least three islands away', color=CUT, fontsize=8, va='center')
letter(d, 'd', -.095, 1.0)
save(fig, 'fig2')
