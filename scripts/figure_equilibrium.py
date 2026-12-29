"""Figure: where the wall sits in equilibrium, and what it costs to move it into a block. Run: python scripts/figure_equilibrium.py
Reads data/equilibrium.csv and data/wall_cost.csv (all pairs, unit: collinear neighbour coupling = 2)."""
import csv
import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 7.5, 'ytick.labelsize': 7.5, 'legend.fontsize': 8, 'legend.frameon': False,
                     'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'pdf.fonttype': 42})
NS = {3: ('#9CC7E8', 'o'), 4: ('#5B9BD0', 's'), 5: ('#1F6BAE', '^'), 6: ('#0A3A66', 'D')}
LS = {0: ('#3A3A3A', 'o'), .5: ('#7A7A7A', 's'), .65: ('#C4511B', '^'), .8: ('#E5A37C', 'D')}


def load(f):
    return [{k: v if k == 'model' else float(v or 'nan') for k, v in r.items()} for r in csv.DictReader(open(ROOT+'/data/'+f))]


E, C = load('equilibrium.csv'), load('wall_cost.csv')


def sel(R, **kw):
    return [r for r in R if all(r[k] == v for k, v in kw.items())]


def col(R, k):
    return np.array([r[k] for r in R])


fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
fig.subplots_adjust(left=.085, right=.985, top=.93, bottom=.085, wspace=.27, hspace=.42)
for a, l, t in ((ax[0, 0], 0., 'point dipoles, $\\ell=0$'), (ax[0, 1], .65, 'long islands, $\\ell=0.65$')):
    for n, (c, m) in NS.items():
        r = sel(E, k=5, n=n, l=l, model='all')
        r = [x for x in r if .09 < x['T'] < 7]
        T = col(r, 'T')
        a.errorbar(T, col(r, 'on_cut'), col(r, 'on_cut_err'), color=c, marker=m, ms=3.5, lw=1.3, label='$n=%d$' % n)
        a.plot(T, col(r, 'disordered'), color=c, lw=1, ls=(0, (2, 1.5)))
    a.set(xscale='log', xlabel='temperature $T$', ylabel='probability', ylim=(-.03, 1.05), xlim=(.09, 7))
    a.set_xticks([.1, .2, .5, 1, 2, 5], ['0.1', '0.2', '0.5', '1', '2', '5'])
    a.minorticks_off()
    a.set_title(t, loc='left')
ax[0, 0].legend(loc='center left', title='solid: wall on a cut\ndashed: no blocks left', title_fontsize=8, alignment='left')
a = ax[1, 0]
for l, (c, m) in LS.items():
    r = sel(C, k=5, l=l, model='all')
    n = col(r, 'n')
    lo, hi, me = (col(r, 'block_'+x) for x in ('low', 'high', 'mean'))
    a.errorbar(n, me, (me-lo, hi-me), color=c, marker=m, ms=4.5, lw=0, elinewidth=1.2)
    a.plot(n, col(sel(C, k=5, l=l, model='nn'), 'block_mean'), color=c, lw=1.2, ls='--')
    a.text(6.15, me[-1], '$\\ell=%g$' % l, color=c if l not in (.8,) else '#A8623A', va='center', fontsize=8)
a.axhline(0, color='.6', lw=.8, zorder=0)
a.set(xlabel='ring width $n$ (loops)', ylabel='energy of the wall in a block\nabove the wall on a cut', xticks=(3, 4, 5, 6), xlim=(2.8, 6.75), ylim=(-1.5, 28.5))
a.text(2.9, 27.8, 'marks: all pairs (bars: range over places)\ndashed: neighbours only, $(n-2)(4b-6a)$', fontsize=7.5, va='top')
a.set_title('cost at zero temperature', loc='left')
a = ax[1, 1]
for m, c, t in (('all', '#C4511B', 'one cut next to\nthe hole corner'), ('mid', '#0B5FA5', 'cuts at least three\nislands from it')):
    r = [x for x in sel(E, k=5, n=5, l=.65, model=m) if .045 < x['T'] < 3]
    T = col(r, 'T')
    a.fill_between(T, col(r, 'cut_min'), col(r, 'cut_max'), color=c, alpha=.45 if m == 'mid' else .25, lw=0)
    a.plot(T, col(r, 'cut_min'), color=c, lw=1.2)
    a.plot(T, col(r, 'cut_max'), color=c, lw=1.2)
a.axhline(1, color='k', lw=.8, ls=':')
a.text(.115, 1.95, 'two cuts one island\naway from hole corners', color='#C4511B', fontsize=8)
a.text(.3, .5, 'all cuts at least three\nislands away', color='#0B5FA5', fontsize=8)
a.set(xscale='log', xlabel='temperature $T$', ylabel='probability of a cut $\\times\\,5$\n(least and most likely cut)', xlim=(.045, 3), ylim=(0, 2.6))
a.set_xticks([.05, .1, .2, .5, 1, 2], ['0.05', '0.1', '0.2', '0.5', '1', '2'])
a.minorticks_off()
a.set_title('$\\ell=0.65$, $n=5$, wall on a cut', loc='left')
for a, s in zip(ax.flat, 'abcd'):
    a.text(-.13, 1.04, s, transform=a.transAxes, fontsize=11, weight='bold', ha='right')
fig.savefig(ROOT+'/figures/equilibrium.png')
