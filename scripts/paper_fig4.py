"""Figure 4 of the paper: how long the islands may be, and up to which temperature the wall stays on a cut. Run: python scripts/paper_fig4.py
Reads data/length_limits.csv, data/wall_sum.csv, data/paper_wall_curve.csv (from scripts/paper_wall_curve.py), data/equilibrium.csv (all pairs of islands, five blocks, cuts at least three islands from the hole corners: model 'mid'). Tables use a = 2; here energies are divided by a."""
from scipy.optimize import brentq
from paper_style import *
import proof_2k_check as C

L, S, E = table('length_limits.csv'), table('wall_sum.csv'), table('equilibrium.csv')
ratio = lambda l: C.dumbbell(l)[0]/C.dumbbell(l)[1]
fig = plt.figure(figsize=(7, 5))
g = fig.add_gridspec(2, 2, height_ratios=(1, 1), hspace=.48, wspace=.28, left=.135, right=.985, top=.94, bottom=.09)

# a: which wall the ground state has, against island length
ax = fig.add_subplot(g[0, 0])
rows = [('all pairs, $n=%d$' % r['n'], r['loose_above'], r['leaves_above']) for r in L][::-1]
rows = [('neighbors only', brentq(lambda l: ratio(l)-.5, .05, .99), brentq(lambda l: ratio(l)-2/3, .05, .99))]+rows
for y, (t, u, v) in enumerate(rows):
    for x0, x1, c in ((0, u, CUT), (u, v, '#7FB2DC'), (v, 1, '#EBA882')):
        ax.barh(y, x1-x0, .66, left=x0, color=c, lw=0)
ax.text(.31, 4, '$2k$ states', color='w', va='center', ha='center', fontsize=8)
ax.text(.67, 4.72, 'loose ends', color='#3E78A8', va='center', ha='center', fontsize=8)
ax.text(.925, 4.72, 'in a block', color=IN, va='center', ha='center', fontsize=8)
for y, (x0, x1), t in ((-1.05, (220/480, 220/300), '220 nm islands'), (-1.8, (470/800, 470/600), '470 nm islands')):
    ax.plot([x0, x1], [y, y], color='k', lw=2.5, solid_capstyle='butt')
    ax.text(x0-.02, y, t, ha='right', va='center', fontsize=8)
ax.set(yticks=range(5), yticklabels=[r[0] for r in rows], xlim=(0, 1), ylim=(-2.3, 5.05), xlabel='island length $\\ell$ / lattice spacing')
ax.tick_params(axis='y', length=0)
letter(ax, 'a', -.16, 1.01)

# b: cost of the wall in a block, per loop
ax = fig.add_subplot(g[0, 1])
x = np.linspace(.001, .95, 200)
ax.plot(x, [4/ratio(l)-6 if l > .02 else 4*C.DIPOLE[1]/C.DIPOLE[0]-6 for l in x], color=GREY, lw=1.2, ls=(0, (5, 2)), label='neighbors only, $4b-6a$')
V = table('paper_wall_curve.csv')
ax.plot(col(V, 'l'), col(V, 'per_loop')/2, color=IN, lw=1.4, label='all pairs, infinite wall')
r = [v for v in S if isinstance(v['ring_8_10'], float)]
ax.plot(col(r, 'l'), col(r, 'ring_8_10')/2, 'o', color='k', ms=5, mfc='w', mew=1.1, label='all pairs, rings $n=8$ to 10')
ax.axhline(0, color='k', lw=.6)
ax.legend(loc='upper right', borderaxespad=0, bbox_to_anchor=(1.02, 1.06))
i = int(np.argmax(col(V, 'per_loop') < 0))
zero = np.interp(0, -col(V, 'per_loop')[i-1:i+1], col(V, 'l')[i-1:i+1])
print('zero at l = %.3f' % zero)
ax.annotate('$\\ell=%.2f$' % zero, (zero, 0), (zero-.12, -.42), ha='center', va='center', fontsize=8, arrowprops=dict(arrowstyle='-', lw=.7, color='k', shrinkB=2))
ax.set(xlabel='island length $\\ell$ / lattice spacing', ylabel='extra cost per loop of a\nwall in a block / $a$', xlim=(-.02, .96), ylim=(-.6, 4.1), yticks=[0, 1, 2, 3])
letter(ax, 'b', -.16, 1.01)

# c, d: probability that the wall sits on a cut
for i, (l, t) in enumerate(((0., 'point dipoles, $\\ell=0$'), (.65, 'long islands, $\\ell=0.65$'))):
    ax = fig.add_subplot(g[1, i])
    for n, (c, m) in WIDTH.items():
        r = [v for v in pick(E, k=5, n=n, l=l, model='mid') if .045 < v['T']/2 < 3.6]
        T = col(r, 'T')/2
        ax.plot(T, col(r, 'disordered'), color=c, lw=1, ls=(0, (2, 1.5)))
        ax.errorbar(T, col(r, 'on_cut'), col(r, 'on_cut_err'), color=c, marker=m, ms=3.2, lw=1.2, elinewidth=.8, label='$n=%d$' % n)
    ax.set(xscale='log', xlabel='temperature $k_BT/a$', ylabel='probability', ylim=(-.03, 1.06), xlim=(.045, 3.6))
    ax.set_xticks([.05, .1, .2, .5, 1, 2], ['0.05', '0.1', '0.2', '0.5', '1', '2'])
    ax.minorticks_off()
    ax.set_title(t, fontsize=8, pad=4)
    if i == 0:
        ax.legend(loc='center left', borderaxespad=.2)
        ax.text(.052, .12, 'solid: wall on a cut\ndashed: order lost', fontsize=8, va='center')
    letter(ax, 'cd'[i])
save(fig, 'fig4')
