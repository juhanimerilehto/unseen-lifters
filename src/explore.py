"""python explore.py explore.parquet exploration_table.csv     (exploration sample only)"""
import sys
import warnings

import numpy as np
import pandas as pd

from ul_common import BANDS, FEATURES, cancel_point, corrected, cross_fit, difference, survivors

warnings.filterwarnings("ignore")
d = pd.read_parquet(sys.argv[1])
X, S, Y, I, age = d[FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy(), d.age.to_numpy()
rows = []
for kind in ("boosting", "standard"):
    p, m = cross_fit(X, S, Y, I, kind)
    for group, ex in (("everyone", np.ones(len(d), bool)), ("2+ years in the sport", d.exp_y.to_numpy() >= 2)):
        for b, (lo, hi) in ({"all ages": (0, 200)} | BANDS).items():
            k = (age >= lo) & (age < hi) & ex
            u, c, g = survivors(S, Y, I, k), corrected(S, Y, p, m, I, k), difference(S, Y, p, m, I, k)
            rows.append(dict(method=kind, group=group, age=b, meets=k.sum(), seen=S[k].mean(), usual=u[0], usual_lo=u[1],
                             usual_hi=u[2], corrected=c[0], corrected_lo=c[1], corrected_hi=c[2], diff=g[0],
                             diff_lo=g[1], diff_hi=g[2], cancel=cancel_point(g[0], S[k].mean())))
t = pd.DataFrame(rows)
t.to_csv(sys.argv[2], index=False)
print(t.round(2).to_string(index=False))
