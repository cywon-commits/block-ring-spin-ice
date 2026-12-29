"""Figure 3 of the paper: exact ground states of a block ring for every coupling ratio r = a/b < 1. Run: python scripts/paper_fig3.py
Lines: the formulas of src/phases_check.py. Marks: exact counts, data/paper_ratio.csv (from scripts/paper_counts.py). Nearest neighbours only."""
from paper_style import *
from phases_check import formula, gap

F3 = [('U', 3), ('D', 3), ('L', 3)]
F1 = [('U', 1), ('D', 1), ('L', 1)]
Q, LILA = 2520*13, '#8A5AA8'                                   # ratios as whole numbers
X = table('paper_ratio.csv')
fig = plt.figure(figsize=(7, 5.3))
g = fig.add_gridspec(2, 1, height_ratios=(1, 1.4), hspace=.47, left=.075, right=.985, top=.88, bottom=.085)
top = g[0].subgridspec(1, 4, width_ratios=(1, 1, 1, 1.55), wspace=.3)
low = g[1].subgridspec(1, 3, wspace=.38)

# a: the wall near one cut; columns 1..5, cut at 3, loops 1..4 from the hole outwards
paths = [('$r<1/2$\nwall on the cut', [3, 3, 3, 3], [(3, .6), (3, 4.5)]),
         ('$1/2<r<2/3$\nends come loose', [2, 3, 3, 4], [(1.6, .6), (2, 1), (3, 1.5), (3, 3.5), (4, 4), (4.4, 4.4)]),
         ('$2/3<r<1$\nwall inside a block', [4, 5, 5, 4], [(3.6, .6), (4, 1), (5, 2), (5.5, 2.5), (4, 4), (3.6, 4.4)])]
for i, (t, d, line) in enumerate(paths):
    ax = fig.add_subplot(top[i])
    for x in (1, 2, 4, 5, 6):
        ax.plot([x, x], [1, 4], color='.8', lw=1.5, zorder=1)
    for j in range(1, 5):
        ax.plot([.5, 6.5], [j, j], color='.8', lw=1.5, zorder=1)
    for j, x in enumerate(d, 1):
        ax.plot(x, j, 'o' if x == 3 else 'D', ms=6.5 if x == 3 else 5.5, color=CUT if x == 3 else IN, zorder=4)
    ax.plot(*np.array(line).T, color='k', lw=1.1, ls=(0, (4, 2)), zorder=3)
    ax.set(xlim=(.3, 6.7), ylim=(.35, 4.7))
    ax.set_title(t, fontsize=8, pad=5)
    ax.axis('off')
    ax.text(3, .2, 'cut', ha='center', va='center', fontsize=8, color=GREY)
    if i == 0:
        letter(ax, 'a', -.02, 1.08)
        ax.annotate('', (.05, 4.4), (.05, .8), arrowprops=dict(arrowstyle='->', color=GREY, lw=.8), annotation_clip=False)
        ax.text(-.42, 2.6, 'outwards', rotation=90, va='center', ha='center', fontsize=8, color=GREY)

# b: regime map
ax = fig.add_subplot(top[3])
ns = np.arange(2, 8)
for n in ns:
    up = .5 if n == 2 else 2/3
    rc = .5 if n == 2 else (2*n-3)/(3*n-4)
    for y, u in ((n+.19, up), (n-.19, rc)):
        for x0, x1, c in ((0, .5, CUT), (.5, u, '#7FB2DC'), (u, 1, '#EBA882')):
            ax.barh(y, x1-x0, .31, left=x0, color=c, lw=0)
    if n > 2:
        ax.plot([rc, rc], [n-.345, n-.035], color='k', lw=1.5)
ax.set(xlim=(.35, .85), ylim=(1.5, 8.3), yticks=ns, xlabel='coupling ratio $r=a/b$', ylabel='ring width $n$')
ax.set_xticks([.4, .5, 2/3, .8], ['0.4', '1/2', '2/3', '0.8'])
ax.set_title('upper bars: $p\\geq2$, both ends loose\nlower bars: $p=1$, outer end only', fontsize=8, pad=5)
letter(ax, 'b', -.13, 1.08)
for x, s, c in ((.425, 'on the cut', CUT), (.583, 'loose ends', '#3E78A8'), (.76, 'in a block', IN)):
    ax.text(x, 7.9, s, ha='center', va='center', fontsize=8, color=c)

R = np.linspace(.4, .8, 3)
# c: cost of one defect in one loop
ax = fig.add_subplot(low[0])
ax.plot(R, 2*R, color=CUT, lw=1.8)
ax.plot(R, 2*(1-R), color=IN, lw=1.8)
ax.plot(R, 4*(1-R), color=IN, lw=1.8, ls=(0, (5, 2)))
ax.plot([.5, 2/3], [1, 4/3], 'o', color='k', ms=4.5, zorder=5)
ax.text(.8, 1.69, 'violated cut, $2a$', color=CUT, ha='right', fontsize=8)
ax.text(.41, .62, 'broken vertex,\nfirst or last loop,\n$2(b-a)$', color=IN, fontsize=8, va='top')
ax.text(.53, 2.3, 'broken vertex,\nmiddle loop, $4(b-a)$', color=IN, fontsize=8, va='center')
ax.text(.5, .84, '$r=1/2$', fontsize=8, ha='center', va='center')
ax.text(.69, 1.29, '$r=2/3$', fontsize=8, va='center')
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='cost of a defect / $b$', xlim=(.4, .8), ylim=(0, 2.6), yticks=[0, .5, 1, 1.5, 2, 2.5])
letter(ax, 'c', -.16, 1.01)

# d: number of ground states, k = 3, n = 4
ax = fig.add_subplot(low[1])
for p, cuts, c, m in ((5, F3, 'k', 'o'), (1, F1, LILA, 's')):
    sp = [Q//2, 5*Q//8] if p == 1 else [Q//2, 2*Q//3]
    edge = [int(.39*Q)]+sp+[int(.79*Q)]
    for lo, hi in zip(edge, edge[1:]):
        w = formula(4, p, cuts, lo+hi, 2*Q)[0]
        ax.plot([lo/Q, hi/Q], [w, w], color=c, lw=1.2, zorder=2)
        if p == 1 and lo < Q//2:                               # the same count as for the larger hole
            continue
        above = lo != Q//2                                     # the two middle counts go below their lines
        ax.text((.645 if p > 1 and not above else (lo+hi)/2/Q), w*(1.3 if above else .78), str(w), ha='center', va='bottom' if above else 'top', fontsize=8, color=c)
    for x in pick(X, p=p):
        s = any(3*x['a'] == 2*x['b'] and p > 1 or 2*x['a'] == x['b'] or p == 1 and 8*x['a'] == 5*x['b'] for _ in (0,))
        ax.plot(x['ratio'], x['states'], m, color=c, ms=5 if s else 3.4, mfc='w' if s else c, mew=1.2 if s else .6, zorder=5 if s else 4)
        if s:
            ax.annotate(str(int(x['states'])), (x['ratio'], x['states']), (-5, 2), textcoords='offset points', ha='right', va='center', fontsize=8, color=c)
ax.set_yscale('log')
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='ground states', xlim=(.385, .8), ylim=(3.5, 12000))
ax.set_yticks([10, 100, 1000, 10000], ['10', '100', '1000', '$10^4$'])
ax.plot([], [], color='k', marker='o', ms=3.4, lw=1.2, label='hole $p=5$')
ax.plot([], [], color=LILA, marker='s', ms=3.4, lw=1.2, label='hole $p=1$')
ax.legend(loc='upper left', handlelength=2, borderaxespad=0)
letter(ax, 'd', -.16, 1.01)

# e: gap. Where the ground states change, the gap falls to zero on both sides (open marks) but is finite at that ratio (filled marks)
ax = fig.add_subplot(low[2])
q = np.arange(int(.39*Q), int(.79*Q))
for p, c, m, sp in ((5, 'k', 'o', (Q//2, 2*Q//3)), (1, LILA, 's', (Q//2, 5*Q//8))):
    y = np.array([gap(4, p, int(z), Q)/Q for z in q])
    for lo, hi in zip((0, *sp), (*sp, Q)):
        part = (q > lo) & (q < hi)
        ax.plot(q[part]/Q, y[part], color=c, lw=1.2, zorder=2 if p > 1 else 3)
    x, z, d = pick(X, p=p), 5 if p > 1 else 6, 0 if p > 1 else 1.4
    ax.plot(col(x, 'ratio'), col(x, 'gap_over_b'), m, color=c, ms=4.4-d, lw=0, zorder=z)
    ax.plot([v/Q for v in sp], [0, 0], m, color=c, ms=5-d, mfc='w', mew=1, zorder=z, clip_on=False)
ax.set(xlabel='coupling ratio $r=a/b$', ylabel='energy gap / $b$', xlim=(.385, .8), ylim=(0, 1.1), yticks=[0, .2, .4, .6, .8, 1])
ax.set_xticks([.4, .5, .6, 2/3, .8], ['0.4', '1/2', '0.6', '2/3', '0.8'])
letter(ax, 'e', -.16, 1.01)
save(fig, 'fig3')
