"""Known-answer simulation: real lifters' records, made-up changes and made-up quitting.

    python simulate.py explore.parquet simulation_results.csv --reps 25 --n 4000

Two worlds. "Record explains it": who comes back depends only on the record so far.
"Hidden slump": lifters about to do worse than their record suggests also stay away more often,
which breaks the assumption every correction here relies on.
Results are saved after every dataset; the same command continues a stopped run.
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")

import numpy as np
import pandas as pd

from ul_common import FEATURES, corrected, cross_fit, survivors

WORLDS = {"record explains it": 0.0, "hidden slump": 0.06}
METHODS = ("standard", "boosting", "TabICL")


def true_change(d):
    a, r = (d.age - 30) / 10, d.rel_total / 15
    return (1.0 - 0.9 * a + 5.5 * np.exp(-1.2 * d.exp_y) - 1.8 * r * np.exp(-0.5 * d.exp_y)
            + 1.2 * (d.last_change.abs() / 8) * (d.last_change < 0)).to_numpy()


def return_logit(d):
    a, r = (d.age - 30) / 10, (d.rel_total / 15).clip(-3, 3)
    return (-0.9 + 0.45 * r * (d.exp_y < 1) + 0.15 * r + 0.25 * d.exp_y.clip(0, 3) + 0.25 * a.clip(0, 4)
            - 0.30 * (d.last_change.abs() / 8) + 1.0 * (d.success_rate.clip(0.3, 1) - 0.75)).to_numpy()


def one(d, rep, world, n, methods):
    g = np.random.default_rng([4711, rep])  # the same lifters and noise in both worlds
    s = d.iloc[g.choice(len(d), n, replace=False)]
    mu, noise = true_change(s), g.normal(0, 8, n)
    pr = 1 / (1 + np.exp(-(return_logit(s) + WORLDS[world] * noise)))
    seen = (g.random(n) < pr).astype(int)
    y = np.where(seen == 1, mu + noise, np.nan)
    X, ids = s[FEATURES].to_numpy(float), np.arange(n)
    groups = {"all": np.ones(n, bool), "35 and over": (s.age >= 35).to_numpy()}
    rows = []
    fits = {m: cross_fit(X, seen, y, ids, m, seed=rep) for m in methods}
    for gname, k in groups.items():
        truth = (mu + noise)[k].mean()
        res = {"came back only": survivors(seen, y, ids, k)}
        res |= {m: corrected(seen, y, p, c, ids, k) for m, (p, c) in fits.items()}
        for m, (e, lo, hi) in res.items():
            p = fits[m][0] if m in fits else None
            rows.append(dict(rep=rep, world=world, group=gname, method=m, truth=truth, est=e, lo=lo, hi=hi,
                             seen=seen[k].mean(),
                             p_error=np.nan if p is None else np.sqrt(np.mean((p[k] - pr[k]) ** 2))))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data"); ap.add_argument("out")
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    a = ap.parse_args()
    d = pd.read_parquet(a.data).drop_duplicates("id").reset_index(drop=True)
    rows = pd.read_csv(a.out).to_dict("records") if os.path.exists(a.out) else []
    done, start = {(r["rep"], r["world"]) for r in rows}, time.time()
    for rep in range(a.reps):
        for w in WORLDS:
            if (rep, w) not in done:
                rows += one(d, rep, w, a.n, a.methods)
                pd.DataFrame(rows).to_csv(a.out, index=False)
        print(rep + 1, round(time.time() - start), "s", flush=True)


if __name__ == "__main__":
    main()
