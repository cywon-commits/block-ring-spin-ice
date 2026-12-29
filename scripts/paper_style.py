"""Shared look of the paper figures: sizes for a 7.0 inch page width, colours, panel letters and the drawing of rings."""
import csv
import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT+'/src')
OUT = ROOT+'/figures/paper/'
CUT, IN, GREY, RED = '#0B5FA5', '#C4511B', '#6B6B6B', '#B3123F'
WIDTH = {3: ('#8FBFE3', 'o'), 4: ('#5B9BD0', 's'), 5: ('#1F6BAE', '^'), 6: ('#0A3A66', 'D')}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'], 'mathtext.fontset': 'stixsans',
                     'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
                     'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .7, 'savefig.dpi': 400, 'pdf.fonttype': 42})


def table(name):
    """rows of a table in data/, numbers as floats"""
    def num(v):
        try:
            return float(v)
        except ValueError:
            return v
    return [{k: num(v) for k, v in r.items()} for r in csv.DictReader(open(ROOT+'/data/'+name))]


def col(rows, key):
    return np.array([r[key] for r in rows])


def pick(rows, **kw):
    return [r for r in rows if all(r[k] == v for k, v in kw.items())]


def letter(ax, s, dx=-.16, dy=1.04):
    ax.text(dx, dy, '(%s)' % s, transform=ax.transAxes, fontsize=10, weight='bold', ha='right', va='bottom')


def arrow(ax, v, w, s, color, size=.62, lw=.9, head=4.5, z=3):
    """island between vertices v and w as an arrow; s = +1 points from v to w"""
    v, w = np.array(v, float), np.array(w, float)
    m, d = (v+w)/2, (w-v)/2*size*s
    ax.annotate('', m+d, m-d, arrowprops=dict(arrowstyle='-|>', mutation_scale=head, lw=lw, color=color, shrinkA=0, shrinkB=0), zorder=z, annotation_clip=False)


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for e in ('pdf', 'png'):
        fig.savefig(OUT+name+'.'+e, metadata={'CreationDate': None} if e == 'pdf' else None)
