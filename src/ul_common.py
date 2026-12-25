"""Shared code for 'The lifters we never see again'.

Unit: one index meet per lifter and calendar year (the last raw full meet of that year).
Seen: the lifter has another raw full meet 9 to 18 months later. Change: annualised change in total.
"""
import hashlib

import duckdb
import numpy as np
import pandas as pd

EXPLORE_SHARE = 0.30
FEATURES = ["male", "age", "exp_y", "n_prior", "days_since_prev", "log_total", "rel_total", "last_change",
            "has_prev", "success_rate", "bodyweight", "place_num", "n_events_year", "tested", "ipf", "usa", "year"]


def is_exploration(name):
    """Fixed, order-free split by lifter. The other 70% stays locked until the plan is registered."""
    h = int(hashlib.sha256(("unseen-lifters|" + name).encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < EXPLORE_SHARE


def build(parquet, first="2012-01-01", last="2018-09-14", exploration=True, names=False):
    """last=2018-09-14 keeps every follow-up window before 15 March 2020."""
    if exploration and last > "2018-09-14":
        raise SystemExit("Exploration must not touch results from 15 March 2020 onwards.")
    con = duckdb.connect()
    con.execute(f"""create table raw as
        select Name, Sex, Date, min(MeetCountry) mc, max(Age) age, min(BodyweightKg) bw, max(TotalKg) total,
               max(try_cast(Place as int)) place_num, bool_or(coalesce(Tested, false)) tested,
               min(coalesce(ParentFederation, Federation)) pf,
               max((coalesce(Squat1Kg,0)>0)::int + (coalesce(Squat2Kg,0)>0)::int + (coalesce(Squat3Kg,0)>0)::int
                 + (coalesce(Bench1Kg,0)>0)::int + (coalesce(Bench2Kg,0)>0)::int + (coalesce(Bench3Kg,0)>0)::int
                 + (coalesce(Deadlift1Kg,0)>0)::int + (coalesce(Deadlift2Kg,0)>0)::int
                 + (coalesce(Deadlift3Kg,0)>0)::int) made,
               max((Squat1Kg is not null)::int + (Squat2Kg is not null)::int + (Squat3Kg is not null)::int
                 + (Bench1Kg is not null)::int + (Bench2Kg is not null)::int + (Bench3Kg is not null)::int
                 + (Deadlift1Kg is not null)::int + (Deadlift2Kg is not null)::int
                 + (Deadlift3Kg is not null)::int) tried
        from '{parquet}'
        where Event='SBD' and Equipment='Raw' and TotalKg>0 and BodyweightKg>0 and Sex in ('M','F')
          and Date < date '{pd.Timestamp(last) + pd.DateOffset(months=18):%Y-%m-%d}'
        group by Name, Sex, Date""")
    names = [r[0] for r in con.execute("select distinct Name from raw order by 1").fetchall()]
    keep = pd.DataFrame({"Name": [n for n in names if is_exploration(n) == exploration]})
    con.register("keep", keep)
    d = con.sql(f"""
        with m as (select raw.* from raw join keep using (Name)),
             s as (select *, lag(total) over w prev_total, lag(Date) over w prev_date,
                          min(Date) over (partition by Name) debut, row_number() over w - 1 n_prior,
                          row_number() over (partition by Name, year(Date) order by Date desc, Sex) r_last,
                          count(*) over (partition by Name, year(Date)) n_events_year
                   from m window w as (partition by Name order by Date, Sex)),
             i as (select * from s where r_last=1 and Date between date '{first}' and date '{last}' and age is not null)
        select i.*, f.Date fdate, f.total ftotal
        from i left join lateral (select Date, total from m where m.Name=i.Name
              and m.Date between i.Date + interval 9 month and i.Date + interval 18 month
              order by abs(date_diff('day', i.Date, m.Date) - 365), m.Date limit 1) f on true
        order by i.Name, i.Date""").df()
    d["id"] = pd.factorize(d.Name)[0]
    d["male"] = (d.Sex == "M").astype(int)
    d["year"] = d.Date.dt.year
    d["exp_y"] = (d.Date - d.debut).dt.days / 365.25
    d["has_prev"] = d.prev_total.notna().astype(int)
    d["days_since_prev"] = (d.Date - d.prev_date).dt.days.fillna(0)
    d["last_change"] = (100 * np.log(d.total / d.prev_total)).clip(-40, 40).fillna(0)
    d["log_total"] = np.log(d.total)
    d["success_rate"] = (d.made / d.tried.where(d.tried > 0)).fillna(-1)
    d["place_num"] = d.place_num.fillna(0).clip(0, 50)
    d["bodyweight"] = d.bw
    d["tested"] = d.tested.astype(int)
    d["ipf"] = (d.pf == "IPF").astype(int)
    d["usa"] = (d.mc == "USA").astype(int)
    b = np.log(d.bw)
    A = np.column_stack([np.ones(len(d)), d.male, b, b ** 2, d.male * b])
    d["rel_total"] = 100 * (d.log_total - A @ np.linalg.lstsq(A, d.log_total, rcond=None)[0])
    d["seen"] = d.fdate.notna().astype(int)
    gap = (d.fdate - d.Date).dt.days / 365.25
    d["change"] = (100 * np.log(d.ftotal / d.total) / gap).clip(-40, 40)
    return d[(["Name"] if names else []) + ["id", "Date", "seen", "change"] + FEATURES]


BANDS = {"under 23": (0, 23), "23-34": (23, 35), "35-49": (35, 50), "50 and over": (50, 200)}


def folds(ids, k=2, seed=0):
    """All rows of one lifter go to the same fold."""
    u = np.unique(ids)
    f = np.random.default_rng(seed).integers(0, k, len(u))
    return f[np.searchsorted(u, ids)]


def nuisance(kind, seed=0, context=None):
    """Returns (model of being seen, model of change)."""
    if kind == "standard":
        from sklearn.linear_model import LogisticRegression, RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import SplineTransformer, StandardScaler
        pre = lambda: (StandardScaler(), SplineTransformer(n_knots=4, degree=3, extrapolation="linear"), StandardScaler())
        return (make_pipeline(*pre(), LogisticRegression(C=0.1, max_iter=2000)),
                make_pipeline(*pre(), RidgeCV(np.logspace(0, 5, 11))))
    if kind == "boosting":
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        kw = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
        return HistGradientBoostingClassifier(**kw), HistGradientBoostingRegressor(**kw)
    if kind == "TabICL":
        from tabicl import TabICLClassifier, TabICLRegressor
        return TabICLClassifier(random_state=seed), TabICLRegressor(random_state=seed)
    raise ValueError(kind)


def cross_fit(X, seen, change, ids, kind, seed=0, context=None):
    """Out-of-fold chance of being seen and expected change for every row, seen or not."""
    p, m, f = np.empty(len(X)), np.empty(len(X)), folds(ids, seed=seed)
    rng = np.random.default_rng(seed)
    for k in np.unique(f):
        tr, te = np.flatnonzero(f != k), f == k
        obs = tr[seen[tr] == 1]
        if context:
            tr = rng.choice(tr, min(context, len(tr)), replace=False)
            obs = rng.choice(obs, min(context, len(obs)), replace=False)
        a, b = nuisance(kind, seed)
        p[te] = a.fit(X[tr], seen[tr]).predict_proba(X[te])[:, 1]
        m[te] = b.fit(X[obs], change[obs]).predict(X[te])
    return np.clip(p, 0.02, 0.98), m


def corrected(seen, change, p, m, ids, mask=None):
    """Doubly robust mean change of everyone, seen or not, with a 95% interval clustered by lifter.
    Assumes that, among lifters with the same record so far, coming back is unrelated to the unseen change."""
    mask = np.ones(len(p), bool) if mask is None else mask
    c = np.where(seen == 1, change, 0.0)
    phi = (m + seen / p * (c - np.where(seen == 1, m, 0.0)))[mask]
    est = phi.mean()
    r = pd.Series(phi - est).groupby(ids[mask]).sum()
    se = np.sqrt((r ** 2).sum()) / len(phi)
    return est, est - 1.96 * se, est + 1.96 * se


def survivors(seen, change, ids, mask=None):
    """The usual answer: mean change of those who came back."""
    mask = (np.ones(len(seen), bool) if mask is None else mask) & (seen == 1)
    y = change[mask]
    r = pd.Series(y - y.mean()).groupby(ids[mask]).sum()
    se = np.sqrt((r ** 2).sum()) / len(y)
    return y.mean(), y.mean() - 1.96 * se, y.mean() + 1.96 * se


def difference(seen, change, p, m, ids, mask):
    """Corrected minus usual average, with an interval that accounts for the two sharing lifters."""
    c = np.where(seen == 1, change, 0.0)
    phi = m + seen / p * (c - np.where(seen == 1, m, 0.0))
    a, b = phi[mask].mean(), change[mask & (seen == 1)].mean()
    share = seen[mask].mean()
    infl = (phi[mask] - a) - np.where(seen[mask] == 1, c[mask] - b, 0.0) / share
    r = pd.Series(infl).groupby(ids[mask]).sum()
    se = np.sqrt((r ** 2).sum()) / mask.sum()
    return a - b, a - b - 1.96 * se, a - b + 1.96 * se


def cancel_point(diff, share_seen):
    """How many points a year worse than their record suggests the missing would have to do to erase the difference."""
    return diff / (1 - share_seen)


def late_gap(X, late_change, seen, ids, seed=0):
    """Residuals of later yearly change and of 'missed the window' after removing the record (cross-fitted)."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    t, f = 1 - seen, folds(ids, k=5, seed=seed)
    ry, rt = np.empty(len(X)), np.empty(len(X))
    kw = dict(max_iter=150, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=40, random_state=seed)
    for k in np.unique(f):
        tr, te = f != k, f == k
        ry[te] = late_change[te] - HistGradientBoostingRegressor(**kw).fit(X[tr], late_change[tr]).predict(X[te])
        rt[te] = t[te] - HistGradientBoostingClassifier(**kw).fit(X[tr], t[tr]).predict_proba(X[te])[:, 1]
    return ry, rt


def _interval(est, infl, ids):
    se = np.sqrt((pd.Series(infl).groupby(ids).sum() ** 2).sum())
    return est, est - 1.96 * se, est + 1.96 * se


def range_estimate(seen, change, p, m, ids, mask, ry, rt, late_ids, late_mask):
    """Three answers for one group, each as (estimate, low, high), clustered by lifter.
    same_record: missing lifters change like returners with the same record.
    late: how much worse a year the late returners did than similar lifters who did not miss the window.
    like_late: missing lifters fall short of their record as much as the late returners did."""
    n, s = mask.sum(), seen[mask].mean()
    c = np.where(seen == 1, change, 0.0)
    phi = (m + seen / p * (c - np.where(seen == 1, m, 0.0)))[mask]
    a, b = phi.mean(), change[mask & (seen == 1)].mean()
    i_a = (phi - a) / n
    i_b = np.where(seen[mask] == 1, c[mask] - b, 0.0) / (n * s)
    y, t = ry[late_mask], rt[late_mask]
    g = (y * t).sum() / (t ** 2).sum()
    i_g = t * (y - g * t) / (t ** 2).sum()
    ia, ig = ids[mask], late_ids[late_mask]
    i_shift = -g * (seen[mask] - s) / n
    both = np.concatenate([ia, ig])
    return dict(usual=_interval(b, i_b, ia), same_record=_interval(a, i_a, ia), late=_interval(g, i_g, ig),
                like_late=_interval(a + g * (1 - s), np.concatenate([i_a + i_shift, (1 - s) * i_g]), both),
                diff_same=_interval(a - b, i_a - i_b, ia),
                diff_late=_interval(a + g * (1 - s) - b, np.concatenate([i_a - i_b + i_shift, (1 - s) * i_g]), both))
