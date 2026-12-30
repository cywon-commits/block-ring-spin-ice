"""Figure: how fast the wall moves when single islands flip, and which real islands hold it on a cut. Run: python scripts/figure_kinetics.py
Reads data/kinetics.csv, data/activation.csv, data/micromag.csv, data/micromag_mesh.csv, data/wall_cost.csv."""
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


def load(f):
    out = []
    for r in csv.DictReader(open(ROOT+'/data/'+f)):
        out.append({k: v if k in ('island', 'model') else float(v or 'nan') for k, v in r.items()})
    return out


K, F = ([r for r in load(f) if r['model'] == 'mid'] for f in ('kinetics.csv', 'activation.csv'))      # all cuts at least three islands from the hole corners
M = load('micromag.csv')
W = [r for r in load('wall_cost.csv') if r['k'] == 5 and r['model'] == 'mid']
fig, ax = plt.subplots(2, 2, figsize=(7.2, 5.6))
fig.subplots_adjust(left=.085, right=.955, top=.93, bottom=.085, wspace=.27, hspace=.42)
for a, l, t in ((ax[0, 0], 0., 'point dipoles, $\\ell=0$'), (ax[0, 1], .65, 'long islands, $\\ell=0.65$')):
    for n, (c, m) in NS.items():
        r = [x for x in K if x['l'] == l and x['n'] == n and x['hops'] >= 10]
        for ok in (True, False):
            s = [x for x in r if (x['disordered'] < .02) == ok]
            a.errorbar([1/x['T'] for x in s], [x['time_per_hop'] for x in s], [x['time_per_hop_err'] for x in s], color=c, marker=m, ms=4, lw=0, elinewidth=1, mfc=c if ok else 'w', label='$n=%d$' % n if ok else None)
        f = [x for x in F if x['l'] == l and x['n'] == n]
        if f:
            f = f[0]
            u = np.array([1/f['T_high'], 1/f['T_low']])
            a.plot(u, np.exp(f['ln_tau0']+f['activation']*u), color=c, lw=1.2)
    a.set(yscale='log', ylim=(1.6e3, 2e5) if l == 0 else (1.2e3, 2.5e5), xlabel='inverse temperature $1/T$', ylabel='time per hop of the wall')
    a.set_title(t, loc='left')
ax[0, 1].legend(loc='lower right', bbox_to_anchor=(1.02, -.02), ncols=2, columnspacing=1, handletextpad=.3, title='open: blocks partly lost', title_fontsize=8, alignment='left')
a = ax[1, 0]
for l, c, m in ((0., '#3A3A3A', 'o'), (.65, '#C4511B', '^')):
    f = [x for x in F if x['l'] == l]
    a.errorbar([x['n'] for x in f], [x['activation'] for x in f], [x['activation_err'] for x in f], color=c, marker=m, ms=5, elinewidth=1.2, capsize=2, ls='')
    w = np.array([x['block_mean'] for x in W if x['l'] == l])
    y, e = np.array([x['activation'] for x in f]), np.array([x['activation_err'] for x in f])
    off = ((y-w)/e**2).sum()/(1/e**2).sum()
    a.plot([3, 4, 5, 6], w+off, color=c, lw=1.2, ls='--')
    a.text(f[-1]['n']+.13, f[-1]['activation'], '$\\ell=%g$' % l, color=c, va='center', fontsize=8)
a.text(2.95, 45.5, 'dashed: cost of the wall in a block\n(zero temperature) plus a constant', fontsize=7.5, va='top')
a.set(xlabel='ring width $n$ (loops)', ylabel='activation energy of a hop', xticks=(3, 4, 5, 6), xlim=(2.8, 6.8), ylim=(0, None))
a.set_title('energy to move the wall by one cut', loc='left')
a = ax[1, 1]
for name, c, m, t in (('220x80x15', '#0B5FA5', 'o', '220 × 80 × 15 nm'), ('470x170x2.5', '#C4511B', '^', '470 × 170 × 2.5 nm')):
    r = [x for x in M if x['island'] == name]
    x = [v['l'] for v in r]
    a.plot(x, [v['cut_over_break4'] for v in r], color=c, marker=m, ms=5, lw=1.4)
    if name == '220x80x15':
        a.plot(*[[v[z] for v in M if v['island'] == name+' fine'] for z in ('l', 'cut_over_break4')], color=c, marker=m, ms=5, mfc='w', lw=0)
        continue
    mesh, cut = list(csv.DictReader(open(ROOT+'/data/micromag_mesh.csv'))), {v['spacing_nm']: v for v in r}
    low = {}
    for v in mesh:
        k = float(v['spacing_nm']), v['state']
        low[k] = min(low.get(k, 1e9), float(v['energy_meV']))
    d = [k for k in cut if (k, 'broken') in low]
    a.plot([cut[k]['l'] for k in d], [cut[k]['cut_meV']/(low[k, 'broken']-low[k, 'ordered']) for k in d], color=c, marker=m, ms=5, mfc='w', lw=0)
    print(*['%d nm: break4 %.2f, ratio %.3f' % (k, low[k, 'broken']-low[k, 'ordered'], cut[k]['cut_meV']/(low[k, 'broken']-low[k, 'ordered'])) for k in d], sep='\n')
for y, t in ((.905, '$n\\geq5$'), (.85, '$n=4$')):                  # rod model, all pairs: the wall leaves above these values
    a.axhline(y, color='k', lw=.8, ls=':')
    a.text(.822, y, t, fontsize=8, va='center')
a.text(.455, 1.2, 'dotted: the wall leaves the cut above\nopen: finer mesh', fontsize=8, va='top')
a.text(.805, .64, '220 × 80 × 15 nm', color='#0B5FA5', fontsize=8, ha='right')
a.text(.595, .77, '470 × 170 × 2.5 nm', color='#C4511B', fontsize=8, ha='right')
a.set(xlabel='island length / lattice spacing', ylabel='violated cut / broken vertex', xlim=(.44, .82), ylim=(.4, 1.3))
a.set_title('energy ratio of real islands (micromagnetics)', loc='left')
for a, s in zip(ax.flat, 'abcd'):
    a.text(-.13, 1.04, s, transform=a.transAxes, fontsize=11, weight='bold', ha='right')
fig.savefig(ROOT+'/figures/kinetics.png')
