"""Figure 5 of the paper: how fast the wall moves, and which real islands hold it on a cut. Run: python scripts/paper_fig5.py
Reads data/kinetics.csv, data/activation.csv, data/wall_cost.csv, data/micromag.csv, data/micromag_mesh.csv. Tables use a = 2; here energies are divided by a."""
from paper_style import *

K, F, M = pick(table('kinetics.csv'), model='mid'), pick(table('activation.csv'), model='mid'), table('micromag.csv')      # all cuts at least three islands from the hole corners
W = pick(table('wall_cost.csv'), k=5, model='mid')
fig, (a, b, c) = plt.subplots(1, 3, figsize=(7, 2.75))
fig.subplots_adjust(left=.075, right=.985, top=.88, bottom=.17, wspace=.42)

# a: time per hop at l = 0.65
for n, (q, m) in WIDTH.items():
    r = [v for v in pick(K, l=.65, n=n) if v['hops'] >= 10]
    for ok in (True, False):
        s = [v for v in r if (v['disordered'] < .02) == ok]
        a.errorbar([2/v['T'] for v in s], [v['time_per_hop'] for v in s], [v['time_per_hop_err'] for v in s], color=q, marker=m, ms=4, lw=0, elinewidth=.9, mfc=q if ok else 'w', label='$n=%d$' % n if ok else None)
    f = pick(F, l=.65, n=n)[0]
    u = np.array([1/f['T_high'], 1/f['T_low']])
    a.plot(2*u, np.exp(f['ln_tau0']+f['activation']*u), color=q, lw=1.1)
a.set(yscale='log', xlabel='inverse temperature $a/k_BT$', ylabel='time per hop / $\\tau_0$', ylim=(8e2, 1.9e5))
a.legend(loc='lower right', ncols=2, columnspacing=.6, handletextpad=.1, borderaxespad=0)
letter(a, 'a', -.12, 1.03)

# b: activation energy against width
for l, q, m in ((0., '#3A3A3A', 'o'), (.65, IN, '^')):
    f = pick(F, l=l)
    y, e = col(f, 'activation')/2, col(f, 'activation_err')/2
    b.errorbar(col(f, 'n'), y, e, color=q, marker=m, ms=4.5, elinewidth=1, capsize=2, ls='')
    w = col(pick(W, l=l), 'block_mean')/2
    off = ((y-w)/e**2).sum()/(1/e**2).sum()
    b.plot([3, 4, 5, 6], w+off, color=q, lw=1.1, ls='--')
    print('l = %g: activation = cost + %.2f +- %.2f (units of a)' % (l, off, (1/e**2).sum()**-.5))
b.text(4.3, 14.2, '$\\ell=0$', color='#3A3A3A', fontsize=8, ha='right')
b.text(5.9, 3.0, '$\\ell=0.65$', color=IN, fontsize=8, ha='right')
b.set(xlabel='ring width $n$', ylabel='activation energy / $a$', xticks=(3, 4, 5, 6), xlim=(2.7, 6.3), ylim=(0, 24), yticks=(0, 5, 10, 15, 20))
letter(b, 'b', -.12, 1.03)

# c: energy ratio of real islands, micromagnetics
for name, q, m in (('220x80x15', CUT, 'o'), ('470x170x2.5', IN, '^')):
    r = pick(M, island=name)
    c.plot(col(r, 'l'), col(r, 'cut_over_break4'), color=q, marker=m, ms=4.5, lw=1.2)
    if name == '220x80x15':
        f = pick(M, island=name+' fine')
        c.plot(col(f, 'l'), col(f, 'cut_over_break4'), color=q, marker=m, ms=4.5, mfc='w', lw=0)
        continue
    cut, low = {v['spacing_nm']: v for v in r}, {}
    for v in table('micromag_mesh.csv'):
        k = v['spacing_nm'], v['state']
        low[k] = min(low.get(k, 1e9), v['energy_meV'])
    d = [k for k in cut if (k, 'broken') in low]
    c.plot([cut[k]['l'] for k in d], [cut[k]['cut_meV']/(low[k, 'broken']-low[k, 'ordered']) for k in d], color=q, marker=m, ms=4.5, mfc='w', lw=0)
for y, t in ((.905, '$n\\geq5$'), (.85, '$n=4$')):                  # rod model, all pairs: the wall leaves the cut above these values
    c.axhline(y, color='k', lw=.8, ls=':')
c.text(.447, .925, '$n\\geq5$', fontsize=8, va='bottom')
c.text(.447, .835, '$n=4$', fontsize=8, va='top')
c.text(.447, 1.19, '$470\\times170\\times2.5$ nm$^3$', color=IN, fontsize=8, va='center')
c.text(.805, .5, '$220\\times80\\times15$ nm$^3$', color=CUT, fontsize=8, ha='right', va='center')
c.set(xlabel='island length $\\ell$ / lattice spacing', ylabel='violated cut / broken vertex', xlim=(.44, .81), ylim=(.42, 1.25), yticks=(.6, .8, 1, 1.2))
letter(c, 'c', -.14, 1.03)
save(fig, 'fig5')
