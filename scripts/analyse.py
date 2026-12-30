"""Summary tables of the large runs. Run: python scripts/analyse.py        reads data/pt (and data/pt/long), data/kmc and data/host, writes data/equilibrium.csv, data/wall_energy.csv,
data/kinetics.csv, data/freezing.csv and data/host.csv. Quantities are means over runs; errors are the larger of the scatter between runs and the binning error."""
import csv
import glob
import os
import re
import sys
import numpy as np
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
import proof_2k_check as C


def write(name, rows):
    with open(ROOT+'/data/'+name, 'w', newline='') as o:
        w = csv.DictWriter(o, list(rows[0]))
        w.writeheader()
        w.writerows([{k: '%.6g' % v if isinstance(v, (float, np.floating)) else v for k, v in r.items()} for r in rows])


def binerr(x, tau_bins=1):
    """error of the mean of x[bins] with bins merged until they are longer than ten correlation times"""
    m = int(min(max(1, np.ceil(10*tau_bins)), len(x)//4))
    y = x[:len(x)//m*m].reshape(-1, m).mean(1)
    return y.std(ddof=1)/len(y)**.5


def merge(runs, f):
    """mean, error of f(run) -> (temperatures, bins)"""
    a = np.array([f(r).mean(1) for r in runs])
    e1 = a.std(0, ddof=1)/len(runs)**.5
    e2 = np.array([[binerr(b, t/(r['meas']/len(b))) for b, t in zip(f(r), np.nan_to_num(r['tau'], nan=1.))] for r in runs])
    return a.mean(0), np.maximum(e1, np.sqrt((e2**2).sum(0))/len(runs)), a


def near(r):
    """wall within one slice of cut c, for every cut. With loose ends the best-fitting boundary of a state with the wall on a cut can be the next one,
    and slices of a cut and of its neighbours are never shared, so these sets do not overlap"""
    p, S = r['pos'], r['pos'].shape[2]
    return np.stack([p[:, :, [(c-1) % S, c, (c+1) % S]].sum(2) for c in r['cb'][:-1]], 2)


def equilibrium():
    rows, slopes, tests = [], [], []
    cost = {(int(r['k']), int(r['n']), float(r['l']), r['model']): r for r in csv.DictReader(open(ROOT+'/data/wall_cost.csv'))}
    groups = {}
    for f in glob.glob(ROOT+'/data/pt/k*_s?.npz')+glob.glob(ROOT+'/data/pt/long/k*_s?.npz'):
        m = re.match(r'k(\d)_n(\d)_l([\d.]+)_(\w+)_s(\d)', os.path.basename(f))
        groups.setdefault((int(m[1]), int(m[2]), float(m[3]), m[4]), []).append((int(m[5]), f))
    for (k, n, l, mode), fs in sorted(groups.items()):
        long = [q for q in fs if '/long/' in q[1]]                 # the longer runs take the place of the first ones, they are not mixed
        if long and len(long) < (8 if n < 5 else 4):
            print('long runs not complete, not used:', k, n, l, mode)
        fs = long if len(long) == (8 if n < 5 else 4) else [q for q in fs if q not in long]
        if not fs:
            continue
        runs = []
        for s, f in sorted(fs):
            r = dict(np.load(f))
            r['s'], r['meas'] = s, int(r['sweeps']*.8/10)
            runs.append(r)
        T = runs[0]['T']
        cb = runs[0]['cb'][:-1]
        E, dE, aE = merge(runs, lambda r: r['E'])
        cut, dcut, acut = merge(runs, lambda r: near(r).sum(2))
        none, dnone, _ = merge(runs, lambda r: r['none'])
        ins, dins, _ = merge(runs, lambda r: 1-r['none']-near(r).sum(2))
        weak, dweak, _ = merge(runs, lambda r: r['weak'])
        each = [merge(runs, lambda r, c=c: near(r)[:, :, c]) for c in range(k)]
        ordered = np.array([r['s'] < 4 for r in runs])
        # t tests of the energy at every temperature: ordered against random starts, first against second half of the runs. In equilibrium 5 % of the p values are below 0.05
        p1 = stats.ttest_ind(aE[ordered], aE[~ordered]).pvalue
        p2 = stats.ttest_1samp([r['E'][:, :20].mean(1)-r['E'][:, 20:].mean(1) for r in runs], 0).pvalue
        tests.append((k, n, l, mode, p1, p2))
        trips = sum(r['trips'].sum() for r in runs)/len(T)/len(runs)
        best = {round(float(r['best']), 3) for r in runs}
        i9 = np.nonzero(weak < .9)[0]
        soft = np.interp(.9, weak[i9[0]-1:i9[0]+1][::-1], T[i9[0]-1:i9[0]+1][::-1]) if len(i9) and i9[0] else np.nan
        for i, t in enumerate(T):
            p = np.array([e[0][i] for e in each])
            dp = np.array([e[1][i] for e in each])
            rows.append(dict(k=k, n=n, l=l, model=mode, islands=int(runs[0]['islands']), T=t, runs=len(runs), energy=E[i], energy_err=dE[i], on_cut=cut[i], on_cut_err=dcut[i], in_block=ins[i], in_block_err=dins[i],
                             disordered=none[i], cut_min=p.min()/p.sum()*k if p.sum() else np.nan, cut_max=p.max()/p.sum()*k if p.sum() else np.nan, cut_err=dp.max()/p.sum()*k if p.sum() else np.nan,
                             weakest_block=weak[i], weakest_block_err=dweak[i], start_p=p1[i], half_p=p2[i], tau_sweeps=10*np.nanmax([r['tau'][i] for r in runs])))
        # energy of the wall inside a block above the wall on a cut: slope of ln(in_block/on_cut) against -1/T where in_block is small but well measured
        ok = (none < .01) & (ins > 2e-4) & (ins < .1) & (dins < .3*ins)
        sl = err = np.nan
        if ok.sum() >= 2:
            A = np.c_[np.ones(ok.sum()), -1/T[ok]]
            fit = np.array([np.linalg.lstsq(A, np.log(np.mean([(1-r['none']-near(r).sum(2)).mean(1)[ok] for q, r in enumerate(runs) if q != o], 0)/cut[ok]), rcond=None)[0][1] for o in range(len(runs))])
            sl, err = fit.mean(), ((fit-fit.mean())**2).sum()**.5*((len(runs)-1)/len(runs))**.5
        half_T = np.interp(.5, cut[(none < .3)][::-1], T[(none < .3)][::-1]) if cut[0] > .5 else np.nan
        a, b = C.dumbbell(l) if l else (2., 18**.5)
        a, b = 2., 2*b/a
        slopes.append(dict(k=k, n=n, l=l, model=mode, wall_energy=sl, wall_energy_err=err, T_fit_low=T[ok].min() if ok.any() else np.nan, T_fit_high=T[ok].max() if ok.any() else np.nan, points=int(ok.sum()), half_T=half_T, nn_formula=(n-2)*(4*b-6*a) if 2*a > b else 4*(b-a)*(n-1)-2*a*n, T0_cost_low=float(cost[k, n, l, mode]['block_low']), T0_cost_mean=float(cost[k, n, l, mode]['block_mean']), T0_cut_split=float(cost[k, n, l, mode]['cut_high']),
                           soft_T=soft, best=min(best), lowest_found_by=sum(abs(r['best']-min(best)) < 2e-3 for r in runs), runs=len(runs), sweeps=int(runs[0]['sweeps']), temperatures=len(T), trips_per_replica=trips, start_p_below_5=np.mean(p1 < .05), half_p_below_5=np.mean(p2 < .05), start_p_min=p1.min(), half_p_min=p2.min()))
    write('equilibrium.csv', rows)
    write('wall_energy.csv', slopes)
    for s in slopes:
        print('k%d n%d l%.2f %-3s | wall energy %6.2f +- %.2f (T %.2f-%.2f) T=0 %5.2f %5.2f nn %5.2f split %.3f| on cut > 1/2 below T=%.2f | trips %5.1f | same lowest %d/%d | p<.05 starts %.2f halves %.2f min %.4f %.4f' % (
            s['k'], s['n'], s['l'], s['model'], s['wall_energy'], s['wall_energy_err'], s['T_fit_low'], s['T_fit_high'], s['T0_cost_low'], s['T0_cost_mean'], s['nn_formula'], s['T0_cut_split'], s['half_T'], s['trips_per_replica'],
            s['lowest_found_by'], s['runs'], s['start_p_below_5'], s['half_p_below_5'], s['start_p_min'], s['half_p_min']))
    a, b = (np.concatenate([t[i] for t in tests]) for i in (4, 5))
    print('all groups, %d temperatures: share of p < 0.05 / 0.01: starts %.3f / %.3f, halves %.3f / %.3f' % (len(a), np.mean(a < .05), np.mean(a < .01), np.mean(b < .05), np.mean(b < .01)))


KB = 8.617333e-5                                              # eV/K


def kinetics():
    """hops: the wall reaches another cut than the one it sat on last. Rate = all hops of a set of runs over their whole ordered time.
    model as in equilibrium.csv: 'mid' has all cuts at least three islands from the hole corners, 'all' has two cuts one island from a corner"""
    rows, fits, sets = [], [], {}
    for f in glob.glob(ROOT+'/data/kmc/k*_s??.npz')+glob.glob(ROOT+'/data/kmc/mid/k*_s??.npz'):
        m = re.match(r'k(\d)_n(\d)_l([\d.]+)_T([\d.]+)_s', os.path.basename(f))
        sets.setdefault((int(m[1]), int(m[2]), float(m[3]), 'mid' if '/mid/' in f else 'all'), {}).setdefault(float(m[4]), []).append(dict(np.load(f)))
    for (k, n, l, mode), g in sorted(sets.items()):
        x, y, e = [], [], []
        for T, runs in sorted(g.items()):
            h = np.array([len(r['hop']) for r in runs])
            t = np.array([float(r['time']) for r in runs])
            H, D = h.sum(), np.average([float(r['none']) for r in runs], weights=t)
            tau = t.sum()/H if H else np.nan
            jk = np.array([(t.sum()-a)/(H-b) if H > b else np.nan for a, b in zip(t, h)])            # leave one run out
            err = max(np.sqrt((len(h)-1)*np.mean((jk-jk.mean())**2)), tau/max(H, 1)**.5) if H else np.nan
            rows.append(dict(k=k, n=n, l=l, model=mode, T=T, runs=len(runs), hops=int(H), total_time=t.sum(), time_per_hop=tau, time_per_hop_err=err, disordered=D, events=sum(float(r['events']) for r in runs)))
            if H >= 10 and D < .02:
                x.append(1/T)
                y.append(np.log(tau))
                e.append(err/tau)
        if len(x) > 2:
            x, y, e = map(np.array, (x, y, e))
            A = np.c_[np.ones(len(x)), x]/e[:, None]
            cov = np.linalg.inv(A.T@A)
            c = cov@A.T@(y/e)
            chi = (((y-c[0]-c[1]*x)/e)**2).sum()/(len(x)-2)
            err = np.sqrt(np.diag(cov)*max(1, chi))
            fits.append(dict(k=k, n=n, l=l, model=mode, points=len(x), T_low=1/x.max(), T_high=1/x.min(), activation=c[1], activation_err=err[1], ln_tau0=c[0], ln_tau0_err=err[0], chi2_per_dof=chi))
    write('kinetics.csv', rows)
    if fits:
        write('activation.csv', fits)
    for r in rows:
        print('n%d l%.2f %s T%.2f | hops %4d | time per hop %10.3g +- %.2g | disordered %.3f' % (r['n'], r['l'], r['model'], r['T'], r['hops'], r['time_per_hop'], r['time_per_hop_err'], r['disordered']))
    for r in fits:
        print('n%d l%.2f %s | activation %.2f +- %.2f, ln tau0 %.2f +- %.2f, chi2 %.1f (%d points, T %.2f-%.2f)' % (r['n'], r['l'], r['model'], r['activation'], r['activation_err'], r['ln_tau0'], r['ln_tau0_err'], r['chi2_per_dof'], r['points'], r['T_low'], r['T_high']))
    # freezing: rate = nu0 exp(-Eb/kT)/tau0 exp(-activation*unit/T); the last hop on cooling at q falls where the rest of the integral of rate/q is one
    out = []
    M = [r for r in csv.DictReader(open(ROOT+'/data/micromag.csv')) if r['island'] == '470x170x2.5']
    for r in fits:
        for m in M:
            U = float(m['unit_K'])
            T = np.linspace(20, 3000, 29801)
            w = np.log(1e9)-r['ln_tau0']-(.626/KB+r['activation']*U)/T-np.log(1/60)
            left = np.cumsum(np.exp(np.minimum(w, 300)))*(T[1]-T[0])
            Tf = T[min(np.searchsorted(left, 1.), len(T)-1)]
            out.append(dict(n=r['n'], l=r['l'], model=r['model'], spacing_nm=m['spacing_nm'], unit_K=U, barrier_eV=.626, cooling_K_per_min=1, freezing_K=Tf, freezing_in_units=Tf/U, inside_fit_range=r['T_low'] <= Tf/U <= r['T_high']))
    if out:
        write('freezing.csv', out)
    for r in out:
        print(r)


def host():
    rows, groups = [], {}
    for f in glob.glob(ROOT+'/data/host/l*_s?.npz'):
        m = re.match(r'l([\d.]+)_link(\d)_t(\d)_s(\d)', os.path.basename(f))
        groups.setdefault((float(m[1]), int(m[2]), int(m[3])), []).append(dict(np.load(f)))
    for (l, link, t), runs in sorted(groups.items()):
        for r in runs:
            r['meas'] = int(r['sweeps']*.8/10)
            r.setdefault('tau', np.ones(len(r['T'])))
        T = runs[0]['T']
        cut, dcut, _ = merge(runs, lambda r: near(r).sum(2))
        none = merge(runs, lambda r: r['none'])[0]
        # the lattice agrees with the block before the wall; when loose ends shift the best-fitting boundary to the slice before the cut, 'block before' is one block too early
        cb, S = runs[0]['cb'][:-1], runs[0]['pos'].shape[2]
        agree = np.mean([sum(r['agree'][:, :, c]+r['agree'][:, :, (c+1) % S]+r['pos'][:, :, (c-1) % S]-r['agree'][:, :, (c-1) % S] for c in cb).mean(1) for r in runs], 0)/np.maximum(1e-12, cut)
        up = np.mean([r['mhost'].mean(1) for r in runs], 0)
        for i in range(len(T)):
            p = np.array([near(r)[i].mean(0) for r in runs])
            d = p.std(0, ddof=1)/len(runs)**.5
            q = p.mean(0)
            rows.append(dict(l=l, links=5*link, loops=t, islands=int(runs[0]['islands']), T=T[i], runs=len(runs), lattice_order=up[i], on_cut=cut[i], on_cut_err=dcut[i], disordered=none[i], cut_min=q.min()/q.sum()*5 if q.sum() else np.nan,
                             cut_max=q.max()/q.sum()*5 if q.sum() else np.nan, cut_err=d.max()/q.sum()*5 if q.sum() else np.nan, lattice_agrees=agree[i], trips_per_replica=sum(r['trips'].sum() for r in runs)/len(T)/len(runs)))
    write('host.csv', rows)
    for r in rows:
        if .1 < r['T'] < 2.6:
            print({a: round(b, 3) if isinstance(b, float) else b for a, b in r.items()})


if __name__ == '__main__':
    for f in sys.argv[1:] or ('equilibrium', 'kinetics', 'host'):
        globals()[f]()
