"""python late_returners.py openpowerlifting_2026-12-19.parquet range_table.csv     (exploration sample only)

Late returners had no meet 9 to 18 months after the index meet but lifted again 18 to 36 months after it. They are
compared with lifters of a similar record who did both, over the same time span. Their shortfall is then applied to
every missing lifter, which gives the second end of the range.
"""
import sys

import duckdb
import numpy as np
import pandas as pd

import ul_common as u


def later_meet(d, parquet, last="2017-03-14", stop="2020-03-15"):
    """First raw full meet 18 to 36 months after index meets up to 14 March 2017, so nothing after 14 March 2020.
    last and stop move that limit for the later replication."""
    k = d[d.Date <= last]
    con = duckdb.connect()
    con.register("k", k[["Name", "Date"]].assign(row=k.index))
    f = con.sql(f"""select k.row, m.Date ldate, max(m.TotalKg) ltotal from k join '{parquet}' m on m.Name=k.Name
        where m.Event='SBD' and m.Equipment='Raw' and m.TotalKg>0 and m.BodyweightKg>0 and m.Sex in ('M','F')
          and m.Date > k.Date + interval 18 month and m.Date <= k.Date + interval 36 month and m.Date < date '{stop}'
        group by k.row, m.Date
        qualify row_number() over (partition by k.row order by m.Date) = 1""").df().set_index("row").sort_index()
    e = k.join(f, how="inner")
    e["gap"] = (e.ldate - e.Date).dt.days / 365.25
    e["late_change"] = (100 * np.log(e.ltotal / np.exp(e.log_total)) / e.gap).clip(-40, 40)
    return k, e


if __name__ == "__main__":
    d = u.build(sys.argv[1], names=True)
    k, e = later_meet(d, sys.argv[1])
    X, S, Y, I = d[u.FEATURES].to_numpy(float), d.seen.to_numpy(), d.change.to_numpy(), d.id.to_numpy()
    p, m = u.cross_fit(X, S, Y, I, "boosting")
    ry, rt = u.late_gap(e[u.FEATURES + ["gap"]].to_numpy(float), e.late_change.to_numpy(), e.seen.to_numpy(), e.id.to_numpy())
    rows = []
    for group, years in (("everyone", 0), ("2+ years in the sport", 2)):
        for b, (lo, hi) in ({"all ages": (0, 200)} | u.BANDS).items():
            a, c = [((x.age >= lo) & (x.age < hi) & (x.exp_y >= years)).to_numpy() for x in (d, e)]
            r = u.range_estimate(S, Y, p, m, I, a, ry, rt, e.id.to_numpy(), c)
            rows.append(dict(group=group, age=b, meets=a.sum(), seen=S[a].mean(), n_late=int((c & (e.seen == 0)).sum()),
                             n_both=int((c & (e.seen == 1)).sum()))
                        | {f"{q}{t}": v for q, z in r.items() for t, v in zip(("", "_lo", "_hi"), z)})
    t = pd.DataFrame(rows)
    t.to_csv(sys.argv[2], index=False)
    print(t.round(2).to_string(index=False))
