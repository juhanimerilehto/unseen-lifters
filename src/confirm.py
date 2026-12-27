"""The registered analysis of dropout. The locked 70% of lifters open only with a link to the registration.

    python src/confirm.py data/openpowerlifting_2026-12-19.parquet --rehearsal --out results_new                               (exploration sample, as a test)
    python src/confirm.py data/openpowerlifting_2026-12-19.parquet --registration https://doi.org/10.5281/zenodo.XXXXXXX --out results_confirm   (locked sample)
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import ul_common as u
from late_returners import later_meet

MAIN, LIMIT, CONTEXT = "boosting", 0.5, 25000       # smallest shift of the average that matters, in points a year; rows TabICLv2 reads per fit


def arguments(what):
    """The locked sample opens only with the link of the registration; --rehearsal uses the exploration sample."""
    ap = argparse.ArgumentParser(); ap.add_argument("data", type=Path, help=what); ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--rehearsal", action="store_true"); ap.add_argument("--registration"); ap.add_argument("--without-gpu", action="store_true")
    a = ap.parse_args()
    if a.rehearsal == bool(a.registration):
        raise SystemExit("Give either --rehearsal or --registration LINK.")
    if a.registration and not re.fullmatch(r"https://doi\.org/10\.5281/zenodo\.\d+|https://github\.com/juhanimerilehto/unseen-lifters/releases/tag/v[\w.-]+", a.registration):
        raise SystemExit("The locked sample stays closed: give the link of the published plan, such as https://doi.org/10.5281/zenodo.1234567")
    a.out.mkdir(parents=True, exist_ok=True)
    return a


def save(a, rows, verdicts):
    t, name = pd.DataFrame(rows), "rehearsal" if a.rehearsal else "confirm"
    t.to_csv(a.out / f"{name}.csv", index=False)
    (a.out / f"{name}.json").write_text(json.dumps(dict(sample="exploration" if a.rehearsal else "locked", registration=a.registration, verdicts=verdicts), indent=1))
    print(t.round(3).to_string(index=False)); print(json.dumps(verdicts, indent=1))


def answers(parquet, exploration, first="2012-01-01", last="2018-09-14", late_last="2017-03-14", stop="2020-03-15", bands=True):
    d = u.build(parquet, first, last, exploration=exploration, names=True); k, e = later_meet(d, parquet, late_last, stop)
    X, S, Y, I = d[u.FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy()
    p, m = u.cross_fit(X, S, Y, I, MAIN)
    ry, rt = u.late_gap(e[u.FEATURES + ["gap"]].to_numpy(float), e.late_change.to_numpy(), e.seen.to_numpy(), e.id.to_numpy()); out = {}
    for b, (lo, hi) in ({"all ages": (0, 200)} | (u.BANDS if bands else {})).items():
        a, c = [((x.age >= lo) & (x.age < hi)).to_numpy() for x in (d, e)]
        out[b] = u.range_estimate(S, Y, p, m, I, a, ry, rt, e.id.to_numpy(), c) | dict(meets=int(a.sum()), seen=S[a].mean(), late_returners=int((c & (e.seen == 0)).sum()))
    return d, out


NAMES = dict(late="H1 shortfall of late returners", diff_late="H2 late-returner answer minus usual", diff_same="same-record answer minus usual", usual="usual answer",
             same_record="same-record answer", like_late="late-returner answer")


def rows_of(res, sample):
    return [dict(sample=sample, age=b, quantity=n, estimate=r[q][0], lo=r[q][1], hi=r[q][2], meets=r["meets"], seen=r["seen"], late_returners=r["late_returners"])
            for b, r in res.items() for q, n in NAMES.items()]


def verdict(r):
    l, g = r["late"], r["diff_late"]
    h1 = "supported: the same-record assumption fails" if l[2] < 0 else "not supported"
    h2 = "supported: the raised average does not survive the check" if g[2] < LIMIT and r["diff_same"][1] > 0 else "not supported"
    way = "dropout hides improvement" if g[1] > 0 else "dropout hides decline" if g[2] < 0 else "the data cannot tell which way dropout distorts the average"
    return {"H1": h1, "H2": h2, "direction": way}


if __name__ == "__main__":
    a = arguments("OpenPowerlifting file"); d, res = answers(a.data, a.rehearsal)
    rows, v = rows_of(res, "2012 to 2018"), {"2012 to 2018": verdict(res["all ages"])}
    X, S, Y, I = d[u.FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy(); L, est = {}, {}
    for kind in ["boosting", "standard"] + ([] if a.without_gpu else ["TabICL"]):
        p, m = u.cross_fit(X, S, Y, I, kind, context=CONTEXT if kind == "TabICL" else None); L[kind] = -(S * np.log(p) + (1 - S) * np.log(1 - p)); est[kind] = u.corrected(S, Y, p, m, I)
        rows += [dict(sample="2012 to 2018", age="all ages", quantity=f"log loss, {kind}", estimate=L[kind].mean()),
                 dict(sample="2012 to 2018", age="all ages", quantity=f"same-record answer, {kind}", **dict(zip(("estimate", "lo", "hi"), est[kind])))]
    if not a.without_gpu:
        q = L["TabICL"] - L["boosting"]; r = u._interval(q.mean(), (q - q.mean()) / len(q), I)
        rows.append(dict(sample="2012 to 2018", age="all ages", quantity="H3 log loss, TabICLv2 minus boosting", estimate=r[0], lo=r[1], hi=r[2]))
        v["2012 to 2018"]["H3"] = "supported" if r[1] > 0 and abs(est["TabICL"][0] - est["boosting"][0]) < 0.3 else "not supported"
    if a.registration:                              # replication in the same lifters after the pandemic
        _, res = answers(a.data, False, "2022-01-01", "2025-06-14", "2023-12-14", "2026-12-15")
        rows += rows_of(res, "2022 to 2025"); v["2022 to 2025"] = verdict(res["all ages"])
    save(a, rows, v)
