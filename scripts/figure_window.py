"""Figure: ground state against island length, all pairs and neighbours only. Run: python scripts/figure_window.py      reads data/length_limits.csv"""
import csv
import os
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import brentq
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import proof_2k_check as C

plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7.5, 'ytick.labelsize': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
L = list(csv.DictReader(open(ROOT+'/data/length_limits.csv')))
f = lambda r: brentq(lambda l: C.dumbbell(l)[0]/C.dumbbell(l)[1]-r, .05, .99)
fig, ax = plt.subplots(figsize=(7.2, 2.9))
fig.subplots_adjust(left=.2, right=.98, top=.9, bottom=.17)
rows = [('all pairs, $n=%s$' % r['n'], float(r['loose_above']), float(r['leaves_above'])) for r in L]+[('neighbours only', f(.5), f(2/3))]
for y, (t, a, b) in enumerate(rows[::-1]):
    for x0, x1, c in ((0, a, '#0B5FA5'), (a, b, '#7FB2DC'), (b, 1, '#EBA882')):
        ax.barh(y, x1-x0, .62, left=x0, color=c, lw=0)
ax.text(.16, 4, '$2k$ states, wall on a cut', color='w', va='center', ha='center', fontsize=8.5)
ax.text(.666, 4, '$8k$, loose', va='center', ha='center', fontsize=7.5)
ax.text(.86, 4, 'wall inside a block', va='center', ha='center', fontsize=8.5)
for y, (x0, x1), t in ((-1, (220/480, 220/300), '220 nm islands'), (-1.75, (470/800, 470/600), '470 nm islands')):
    ax.plot([x0, x1], [y, y], color='k', lw=2.5, solid_capstyle='butt')
    ax.text(x0-.012, y, t, ha='right', va='center', fontsize=8)
ax.set(yticks=range(5), yticklabels=[r[0] for r in rows[::-1]], xlim=(0, 1), ylim=(-2.2, 4.5), xlabel='island length / lattice spacing')
ax.set_title('five blocks, cuts at least three islands from the hole corners', loc='left')
fig.savefig(ROOT+'/figures/length_window.png')
