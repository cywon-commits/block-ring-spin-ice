"""Figure 1 of the paper: the block ring and its number of ground states. Run: python scripts/paper_fig1.py
Reads data/paper_sizes.csv and data/paper_blocks.csv (from scripts/paper_counts.py)."""
from paper_style import *
import proof_2k_check as C
from stage4_expected import blocks, reference

N, P, CUTS = 3, 5, [('U', 3), ('R', 5), ('R', 1), ('D', 3), ('L', 3)]
TINT = {1: '#DCE9F5', -1: '#FBE9D3'}
isl = C.ring(N, P, CUTS)
at, g, ref = C.arms(isl), blocks(isl), reference(isl)
cut_at = {v for v, l in at.items() if len(l) == 2 and l[0][2] == l[1][2]}


def on(cut, v):
    s, c = cut
    return {'U': v[0] == c and v[1] > P, 'D': v[0] == c and v[1] < 1, 'R': v[1] == c and v[0] > P, 'L': v[1] == c and v[0] < 1}[s]


# block signs: every cut satisfied except the first one
sign = {int(g[0]): 1}
todo = [int(g[0])]
while todo:
    x = todo.pop()
    for v in cut_at:
        if on(CUTS[0], v):
            continue
        p, q = (int(g[at[v][i][0]]) for i in (0, 1))
        for y, z in ((p, q), (q, p)):
            if y == x and z not in sign:
                sign[z] = -sign[x]
                todo.append(z)
s = ref*np.array([sign[int(x)] for x in g])
J = C.couplings(isl, 9, 20)
assert sum(w*s[i]*s[j] for (i, j), w in J.items()) == C.levels(len(isl), J, 0)[0][0]           # it is a ground state

fig = plt.figure(figsize=(7, 3.75))
ax = fig.add_axes([.012, .015, .475, .9])
full = C.ring(N, P, [])
for x in range(1-N, P+N+1):                                    # tint the block of every vertex
    for y in range(1-N, P+N+1):
        v = (x, y)
        if v not in at:
            continue
        if v in cut_at:
            for i, d, h in at[v]:
                e = .5*d
                xy = (x+min(e, 0), y-.5) if h else (x-.5, y+min(e, 0))
                ax.add_patch(plt.Rectangle(xy, .5 if h else 1, 1 if h else .5, color=TINT[sign[int(g[i])]], lw=0, zorder=0))
        else:
            ax.add_patch(plt.Rectangle((x-.5, y-.5), 1, 1, color=TINT[sign[int(g[at[v][0][0]])]], lw=0, zorder=0))
for v, w in set(full)-set(isl):
    m, d = (np.array(v)+w)/2, (np.array(w)-v)*.31
    ax.plot(*np.array([m-d, m+d]).T, color='.45', lw=.8, ls=(0, (1.2, 1.2)), zorder=2)
for (v, w), t in zip(isl, s):
    arrow(ax, v, w, t, '.2')
for v in cut_at:
    if on(CUTS[0], v):
        ax.plot(*v, 'o', ms=5.5, color=RED, zorder=5)
ax.plot([3, 3], [P+.35, P+N+.65], color=RED, lw=1.6, zorder=4)
ax.text(3, P+N+.95, 'wall', color=RED, ha='center', va='center')
for t, x, y in (('cut', 3, 1-N-.95), ('cut', 1-N-.9, 3.0), ('cut', P+N+.9, 5), ('cut', P+N+.9, 1)):
    ax.text(x, y, t, color=GREY, ha='center', va='center', fontsize=8, rotation=0 if y < 0 else 90)
ax.text(3, 3, 'hole', color=GREY, ha='center', va='center')
ax.set(xlim=(1-N-1.3, P+N+1.3), ylim=(1-N-1.3, P+N+1.3), aspect='equal')
ax.axis('off')
ax.text(.0, 1.0, '(a)', transform=ax.transAxes, fontsize=10, weight='bold', va='bottom')

# b: the vertices
top = fig.add_axes([.53, .575, .46, .34])
top.set(xlim=(0, 9.6), ylim=(-1.35, 1.95), aspect='equal')
top.axis('off')
top.text(-.02, 1.0, '(b)', transform=top.transAxes, fontsize=10, weight='bold', va='bottom', ha='left')
U = {'E': (1, 0), 'N': (0, 1), 'W': (-1, 0), 'S': (0, -1)}
for x, arms, t, c in ((1.4, dict(E=1, W=1, N=-1, S=-1), 'inside a block', '.2'), (4.8, dict(E=1, W=-1), 'satisfied cut', '.2'), (8.2, dict(E=1, W=1), 'violated cut', RED)):
    for q, o in arms.items():
        a = 1 if q in 'EW' else -1
        arrow(top, (x, 0), (x+1.05*U[q][0], 1.05*U[q][1]), o, c, size=.72, lw=1.3, head=8)
    if len(arms) == 2:
        for y in (.62, -.62):
            top.plot([x, x], [y-.34, y+.34], color='.45', lw=1, ls=(0, (1.2, 1.2)))
    top.plot(x, 0, 'o', ms=3.5 if c != RED else 5.5, color=c)
    top.text(x, 1.5, t, ha='center', va='center', fontsize=8, color='k' if c != RED else RED)

# c: against size
S = table('paper_sizes.csv')
c = fig.add_axes([.585, .125, .165, .335])
for t, k, m, f in (('odd cylinder, no cuts', IN, 's', 'w'), ('ring, five cuts', CUT, 'o', CUT), ('odd cylinder, two cuts', IN, '|', IN)):
    r = pick(S, system=t)
    c.plot(col(r, 'islands'), col(r, 'states'), color=k, marker=m, mfc=f, ms=4 if m != '|' else 5, lw=1.1)
c.set(yscale='log', ylim=(1.5, 5000), xlim=(0, 490), xlabel='number of islands', ylabel='ground states')
c.set_xticks([0, 200, 400])
c.set_yticks([10, 100, 1000], ['10', '100', '1000'])
c.text(165, 1500, 'odd cylinder,\nno cuts', color=IN, fontsize=8, va='center')
c.text(475, 14, 'ring, 5 cuts', color=CUT, fontsize=8, ha='right', va='bottom')
c.text(135, 3.6, 'cylinder, 2 cuts', color=IN, fontsize=8, va='center')
letter(c, 'c', -.3, 1.0)

# d: against the number of cuts
B = table('paper_blocks.csv')
d = fig.add_axes([.84, .125, .15, .335])
d.plot([2.6, 9.4], [5.2, 18.8], color='.6', lw=1, zorder=1)
d.plot([3.6, 8.4], [2, 2], color='.6', lw=1, ls='--', zorder=1)
for k in range(3, 10):
    w = {x['states'] for x in pick(B, k=k)}
    assert w == {2*k if k % 2 else 2}
    d.plot(k, w.pop(), 'o', color=CUT, mfc=CUT if k % 2 else 'w', ms=4.5, zorder=3)
d.set(xlim=(2.4, 9.8), ylim=(0, 20), xlabel='number of cuts $k$', ylabel='ground states', xticks=(3, 5, 7, 9), yticks=(0, 5, 10, 15, 20))
d.text(4.6, 13.6, '$2k$', ha='center')
d.text(9.6, 3.1, '$k$ even: 2', ha='right', fontsize=8)
letter(d, 'd', -.34, 1.0)
save(fig, 'fig1')
