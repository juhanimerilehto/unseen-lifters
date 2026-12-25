"""python compare_methods.py explore.parquet method_table.csv [--n 45579] [--methods standard boosting TabICL]

Which method predicts best who comes back and how much they change? Every method predicts the same held-out lifters.
"""
import argparse
import time
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

import ul_common as u

ap = argparse.ArgumentParser()
ap.add_argument("data"); ap.add_argument("out")
ap.add_argument("--n", type=int, default=0, help="use only this many lifters (0 = all)")
ap.add_argument("--methods", nargs="+", default=["standard", "boosting", "TabICL"])
a = ap.parse_args()
d = pd.read_parquet(a.data)
if a.n:
    d = d[d.id.isin(np.random.default_rng(1).choice(d.id.unique(), a.n, replace=False))].reset_index(drop=True)
X, S, Y, I = d[u.FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy()
seen, loss, rows = S == 1, {}, []
for kind in a.methods:
    start = time.time()
    p, m = u.cross_fit(X, S, Y, I, kind)
    q = -np.where(seen, np.log(p), np.log(1 - p))
    loss[kind] = q
    gap = (0.0, 0.0, 0.0) if kind == a.methods[0] else u._interval(
        (q - loss[a.methods[0]]).mean(), ((q - loss[a.methods[0]]) - (q - loss[a.methods[0]]).mean()) / len(q), I)
    est = u.corrected(S, Y, p, m, I)
    rows.append(dict(method=kind, meets=len(d), log_loss=q.mean(), vs_first=gap[0], vs_first_lo=gap[1], vs_first_hi=gap[2],
                     auc=roc_auc_score(S, p), change_error=np.sqrt(np.mean((Y - m)[seen] ** 2)),
                     same_record=est[0], lo=est[1], hi=est[2], seconds=time.time() - start))
    pd.DataFrame(rows).to_csv(a.out, index=False)
    print(pd.DataFrame(rows[-1:]).round(4).to_string(index=False), flush=True)
