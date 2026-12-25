"""python simulate_range.py explore.parquet simulation_range.csv --reps 100 --n 12000

Known-answer test of the two ends of the range. Late returning is planted as well: in the slump world, lifters doing
worse than their record suggests are also less likely to come back late.
"""
import argparse
import os
import warnings

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd

import ul_common as u
from simulate import WORLDS, return_logit, true_change


def one(d, rep, world, n):
    g = np.random.default_rng([4712, rep])
    s = d.iloc[g.choice(len(d), n, replace=False)]
    mu, noise = true_change(s), g.normal(0, 8, n)
    seen = (g.random(n) < 1 / (1 + np.exp(-(return_logit(s) + WORLDS[world] * noise)))).astype(int)
    later = g.random(n) < 1 / (1 + np.exp(-(np.where(seen == 1, 0.5, -1.6) + WORLDS[world] * noise)))
    span = g.uniform(1.5, 3, n)
    X, ids, y = s[u.FEATURES].to_numpy(float), np.arange(n), np.where(seen == 1, mu + noise, np.nan)
    p, m = u.cross_fit(X, seen, y, ids, "boosting", seed=rep)
    ry, rt = u.late_gap(np.column_stack([X, span])[later], (mu + noise + g.normal(0, 4, n))[later], seen[later], ids[later], seed=rep)
    out = []
    for name, k in {"all": np.ones(n, bool), "35 and over": (s.age >= 35).to_numpy()}.items():
        r = u.range_estimate(seen, y, p, m, ids, k, ry, rt, ids[later], k[later])
        truth = (mu + noise)[k].mean()
        true_gap = noise[k & (seen == 0)].mean() - noise[k & (seen == 1)].mean()
        out += [dict(rep=rep, world=world, group=name, method=q, truth=true_gap if q == "late" else truth, est=e, lo=lo, hi=hi,
                     seen=seen[k].mean(), p_error=np.nan) for q, (e, lo, hi) in r.items() if not q.startswith("diff")]
    return out


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("data"); a.add_argument("out")
    a.add_argument("--reps", type=int, default=100); a.add_argument("--n", type=int, default=12000)
    a = a.parse_args()
    d = pd.read_parquet(a.data).drop_duplicates("id").reset_index(drop=True)
    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
    done = {r["rep"] for r in rows}
    for rep in range(a.reps):
        if rep not in done:
            for w in WORLDS:
                rows += one(d, rep, w, a.n)
            pd.DataFrame(rows).to_csv(a.out, index=False)
