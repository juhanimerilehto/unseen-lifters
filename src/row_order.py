"""python row_order.py explore.parquet row_order.csv     (exploration sample, needs a GPU)

Does TabICLv2 give the same answer when its training rows come in another order? Same rows, same seed, same held-out lifters."""
import gc
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from tabicl import TabICLClassifier, TabICLRegressor

import ul_common as u

d = pd.read_parquet(sys.argv[1]); X, S, Y, I = d[u.FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy(); f, rows = u.folds(I), []


def one(model, A, b, new, chance):
    m = model(random_state=0).fit(A, b); r = m.predict_proba(new)[:, 1] if chance else m.predict(new)
    del m; gc.collect(); torch.cuda.empty_cache()
    return r


ORDERS = {"sorted by lifter": lambda t: t} | {f"shuffled, seed {s}": lambda t, s=s: np.random.default_rng(s).permutation(t) for s in range(1, 6)}
ORDERS["sorted by date"] = lambda t: t[np.argsort(d.Date.to_numpy()[t], kind="stable")]
for name, order in ORDERS.items():
    p, m = np.empty(len(X)), np.empty(len(X))
    for k in (0, 1):
        tr, te = order(np.flatnonzero(f != k)), f == k; obs = tr[S[tr] == 1]
        p[te], m[te] = one(TabICLClassifier, X[tr], S[tr], X[te], True), one(TabICLRegressor, X[obs], Y[obs], X[te], False)
    p = np.clip(p, 0.02, 0.98); e = u.corrected(S, Y, p, m, I)
    rows.append(dict(order=name, log_loss=-(S * np.log(p) + (1 - S) * np.log(1 - p)).mean(), auc=roc_auc_score(S, p), change_error=np.sqrt(np.mean((Y - m)[S == 1] ** 2)),
                     same_record=e[0], lo=e[1], hi=e[2], mean_chance=p.mean()))
    pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
print(pd.DataFrame(rows).round(4).to_string(index=False))
