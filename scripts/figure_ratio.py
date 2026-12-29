"""Figure: how the ground states of a block ring change with the coupling ratio r = a/b. Run: python scripts/figure_ratio.py
All curves are the formulas of src/phases_check.py (energies in units of b, nearest neighbours, zero temperature)."""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
from phases_check import formula, gap

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
CUT, IN, GREY = '#0B5FA5', '#C4511B', '#6B6B6B'
F3 = [('U', 3), ('D', 3), ('L', 3)]
F1 = [('U', 1), ('D', 1), ('L', 1)]
Q = 2520*13                                                # ratios as whole numbers
fig = plt.figure(figsize=(7.2, 5.9))
g = fig.add_gridspec(2, 1, height_ratios=(1, 1.35), hspace=.5, left=.075, right=.985, top=.89, bottom=.08)
top = g[0].subgridspec(1, 4, width_ratios=(1, 1, 1, 1.45), wspace=.3)
low = g[1].subgridspec(1, 3, wspace=.36)

# a: the wall near one cut; columns 1..5, cut at 3, loops 1..4 from the hole outwards
paths = [('$r<1/2$\nwall on the cut', [3, 3, 3, 3], [(3, .6), (3, 4.6)]),
         ('$1/2<r<2/3$\nends come loose', [2, 3, 3, 4], [(1.6, .6), (2, 1), (3, 1.5), (3, 3.5), (4, 4), (4.5, 4.5)]),
         ('$2/3<r<1$\nwall inside a block', [4, 5, 5, 4], [(3.6, .6), (4, 1), (5, 2), (5.5, 2.5), (4, 4), (3.6, 4.4)])]
for i, (t, d, line) in enumerate(paths):
    ax = fig.add_subplot(top[i])
    n = 4
    for x in (1, 2, 4, 5, 6):
        ax.plot([x, x], [1, n], color='.8', lw=1.5, zorder=1)
    for j in range(1, n+1):
        ax.plot([.5, 6.5], [j, j], color='.8', lw=1.5, zorder=1)
    for j, x in enumerate(d, 1):
        ax.plot(x, j, 'o' if x == 3 else 'D', ms=7.5 if x == 3 else 6.5, color=CUT if x == 3 else IN, zorder=4)
    ax.plot(*np.array(line).T, color='k', lw=1.2, ls=(0, (4, 2)), zorder=3)
    ax.set(xlim=(.3, 6.7), ylim=(.35, 5))
    ax.set_title(t, fontsize=8)
    ax.axis('off')
    ax.text(3, .18, 'cut', ha='center', va='center', fontsize=7.5, color=GREY)
    if i == 0:
        ax.text(-.02, 1.17, 'a', transform=ax.transAxes, fontsize=11, weight='bold', ha='right')
        ax.annotate('', (.05, 4.6), (.05, 1), arrowprops=dict(arrowstyle='->', color=GREY, lw=.8), annotation_clip=False)
        ax.text(-.35, 2.8, 'hole to outside', rotation=90, va='center', ha='center', fontsize=7.5, color=GREY)

# b: regime map
ax = fig.add_subplot(top[3])
ns = np.arange(2, 9)
for n in ns:
    e = [0, .5, .5 if n == 2 else 2/3, 1]
    rc = .5 if n == 2 else (2*n-3)/(3*n-4)
    for y, up, col in ((n+.18, e[2], None), (n-.18, rc, None)):
        ax.barh(y, .5, .3, color=CUT, lw=0)
        ax.barh(y, up-.5, .3, left=.5, color='#7FB2DC', lw=0)
        ax.barh(y, 1-up, .3, left=up, color='#EBA882', lw=0)
    if n > 2:
        ax.plot([rc, rc], [n-.33, n-.03], color='k', lw=1.6)
ax.axvline(2/3, color='k', lw=.8, ls=':', ymin=0, ymax=.88)
ax.set(xlim=(.35, .85), ylim=(1.5, 9.4), yticks=ns, xlabel='coupling ratio $r=a/b$', ylabel='ring width $n$')
ax.set_xticks([.4, .5, .6, 2/3, .8], ['0.4', '1/2', '0.6', '2/3', '0.8'])
ax.set_title('upper bar $p\\geq2$: both ends loose\nlower bar $p=1$: outer end only', fontsize=8)
ax.text(-.17, 1.17, 'b', transform=ax.transAxes, fontsize=11, weight='bold', ha='right')
for x, s, c in ((.425, 'on cut', CUT), (.583, 'loose ends', '#3E78A8'), (.76, 'in block', IN)):
    ax.text(x, 8.85, s, ha='center', va='center', fontsize=7.5, color=c)

r = np.arange(int(.4*Q), int(.8*Q))
R = r/Q
# c: cost of one defect in one loop
ax = fig.add_subplot(low[0])
ax.plot(R, 2*R, color=CUT, lw=2)
ax.plot(R, 2*(1-R), color=IN, lw=2)
ax.plot(R, 4*(1-R), color=IN, lw=2, ls=(0, (5, 2)))
ax.plot([.5, 2/3], [1, 4/3], 'o', color='k', ms=5, zorder=5)
ax.text(.8, 1.67, 'violated cut, $2a$', color=CUT, ha='right', fontsize=8)
ax.text(.41, .62, 'broken vertex,\nfirst or last loop,\n$2(b-a)$', color=IN, fontsize=8, va='top')
ax.text(.525, 2.3, 'broken vertex,\nmiddle loop, $4(b-a)$', color=IN, fontsize=8, va='center')
ax.annotate('$r=1/2$', (.5, 1), (.5, .82), fontsize=8, ha='center', va='center')
ax.annotate('$r=2/3$', (2/3, 4/3), (.698, 1.31), fontsize=8, va='center')
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='energy cost / $b$', xlim=(.4, .8), ylim=(0, 2.6), yticks=[0, .5, 1, 1.5, 2, 2.5])
ax.text(-.2, 1.04, 'c', transform=ax.transAxes, fontsize=11, weight='bold', ha='right')

# d: number of ground states, k = 3, n = 4
ax = fig.add_subplot(low[1])
for p, cuts, c, m, lab in ((5, F3, 'k', 'o', 'hole $p=5$'), (1, F1, '#8A5AA8', 's', 'hole $p=1$')):
    sp = [Q//2, 5*Q//8] if p == 1 else [Q//2, 2*Q//3]
    edge = [int(.4*Q)]+sp+[int(.8*Q)]
    for lo, hi in zip(edge, edge[1:]):
        w = formula(4, p, cuts, lo+hi, 2*Q)[0]
        ax.plot([lo/Q, hi/Q], [w, w], color=c, lw=2, label=lab if lo == edge[0] else None, ls='-' if p > 1 else (0, (4, 1.5)))
        if p == 1 and lo < Q//2:                           # same line as for the larger hole
            continue
        ax.text((lo+hi)/2/Q, w*(1.13 if p > 1 or lo > Q//2 else .88), str(w), ha='center', va='bottom' if p > 1 or lo > Q//2 else 'top', fontsize=7.5, color=c)
    for q in sp:
        w = formula(4, p, cuts, q, Q)[0]
        ax.plot(q/Q, w, m, color=c, ms=5, mfc='w', mew=1.5, zorder=5)
        ax.annotate(str(w), (q/Q, w), (-5, 0) if q == Q//2 else (-5, 3), textcoords='offset points', ha='right', va='center', fontsize=7.5, color=c)
ax.set_yscale('log')
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='number of ground states', xlim=(.4, .8), ylim=(3.5, 20000))
ax.set_yticks([10, 100, 1000, 10000], ['10', '100', '1k', '10k'])
ax.legend(loc='upper left', title='$k=3,\\ n=4$', title_fontsize=8, handlelength=2.4, borderaxespad=.1)
ax.text(-.2, 1.04, 'd', transform=ax.transAxes, fontsize=11, weight='bold', ha='right')

# e: gap. Where the ground states change, the levels cross: the gap falls to zero on both sides (open marks), while the gap at that ratio is finite (filled)
ax = fig.add_subplot(low[2])
for p, c, s, m, sp in ((5, 'k', '-', 'o', (Q//2, 2*Q//3)), (1, '#8A5AA8', (0, (4, 1.5)), 's', (Q//2, 5*Q//8))):
    y = np.array([gap(4, p, int(q), Q)/Q for q in r])
    edge = [r[0]-1, *sp, r[-1]+1]
    for lo, hi in zip(edge, edge[1:]):
        part = (r > lo) & (r < hi)
        ax.plot(R[part], y[part], color=c, lw=2, ls=s, label={5: 'hole $p\\geq2$', 1: 'hole $p=1$'}[p] if lo == edge[0] else None)
    z = 6 if p > 1 else 7
    ax.plot([q/Q for q in sp], [0, 0], m, color=c, ms=5 if p > 1 else 3, mfc='w', mew=1.2, zorder=z, clip_on=False)
    ax.plot([q/Q for q in sp], [gap(4, p, q, Q)/Q for q in sp], m, color=c, ms=6 if p > 1 else 3.5, zorder=z)
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='gap / $b$', xlim=(.4, .8), ylim=(0, 1.75), yticks=[0, .25, .5, .75, 1])
ax.set_xticks([.4, .5, .6, 2/3, .8], ['0.4', '1/2', '0.6', '2/3', '0.8'])
ax.legend(loc='upper left', handlelength=2.4, borderaxespad=.1, title='$n=4$; filled: at that ratio,\nopen: limit from both sides', title_fontsize=8, alignment='left')
ax.text(-.2, 1.04, 'e', transform=ax.transAxes, fontsize=11, weight='bold', ha='right')
fig.savefig(ROOT+'/figures/ground_states_by_ratio.png')
