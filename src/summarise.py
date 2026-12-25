"""python summarise.py simulation_standard.csv [more.csv ...]     bias, error and coverage by world, group and method"""
import sys

import numpy as np
import pandas as pd


def table(d):
    d = d.assign(err=d.est - d.truth, hit=(d.lo <= d.truth) & (d.truth <= d.hi), width=d.hi - d.lo)
    g = d.groupby(["world", "group", "method"], sort=False)
    t = g.agg(reps=("rep", "nunique"), truth=("truth", "mean"), seen=("seen", "mean"), bias=("err", "mean"),
              bias_mc_se=("err", "sem"), median_err=("err", "median"), rmse=("err", lambda e: np.sqrt((e ** 2).mean())),
              typical_err=("err", lambda e: e.abs().median()), coverage=("hit", "mean"), width=("width", "median"),
              p_error=("p_error", "mean"))
    return t.reset_index()


if __name__ == "__main__":
    for f in sys.argv[1:]:
        print(f); print(table(pd.read_csv(f)).round(2).to_string(index=False))
