"""Extra energy per loop of a wall in a block, infinite wall, all pairs, on a fine grid of island lengths (for figure 4b). Run: python scripts/paper_wall_curve.py
Same sums as scripts/wall_sum.py, which also compares them with rings; writes data/paper_wall_curve.csv. Unit: collinear neighbor coupling a = 2."""
import csv
from multiprocessing import Pool
import numpy as np
from wall_sum import wall, ROOT


def row(l):
    (b1, c1), (b2, c2) = [(wall(l, R, False), wall(l, R, True)) for R in (18, 36)]
    return l, round(float(b2+(b2-b1)/3-c2-(c2-c1)/3), 4)       # what is left out falls as 1/R^2


if __name__ == '__main__':
    with Pool(4) as p:
        rows = p.map(row, [round(x, 3) for x in np.arange(0, .951, .025)])
    with open(ROOT+'/data/paper_wall_curve.csv', 'w', newline='') as o:
        w = csv.writer(o)
        w.writerow(('l', 'per_loop'))
        w.writerows(rows)
