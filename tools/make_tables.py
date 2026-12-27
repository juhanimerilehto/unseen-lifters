"""Writes every table and quoted number of the report from results/*.csv, so that text and data cannot drift apart.

    python tools/make_tables.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, T = ROOT / "results", ROOT / "paper" / "tables"
T.mkdir(parents=True, exist_ok=True)
rng, met = pd.read_csv(R / "range_table.csv"), pd.read_csv(R / "method_table.csv")
sim, sr = pd.read_csv(R / "simulation_methods.csv"), pd.read_csv(R / "simulation_range.csv")
num = lambda v, d=1: f"{v:.{d}f}".replace("-", "$-$")
big = lambda v: f"{int(v):,}".replace(",", "\\,")
END = "\n\\bottomrule%\n"


def summary(d):
    d = d.assign(err=d.est - d.truth, hit=(d.lo <= d.truth) & (d.truth <= d.hi), width=d.hi - d.lo)
    return d.groupby(["world", "group", "method"]).agg(reps=("rep", "nunique"), truth=("truth", "mean"), bias=("err", "mean"),
                                                       rmse=("err", lambda v: np.sqrt((v ** 2).mean())), cov=("hit", "mean"), width=("width", "median"))


L = []
for g, name in (("everyone", "All lifters"), ("2+ years in the sport", "Two or more years")):
    for i, (_, r) in enumerate(rng[rng.group == g].iterrows()):
        cell = lambda k: f"{num(r[k])} [{num(r[k + '_lo'])}, {num(r[k + '_hi'])}]"
        L.append(" & ".join([name if i == 0 else "", r.age.capitalize().replace("-", "--"), big(r.meets), f"{100 * r.seen:.0f}", cell("usual"), cell("same_record"), cell("like_late")]) + r" \\")
    L.append(r"\addlinespace")
(T / "real.tex").write_text("\n".join(L[:-1]) + END)

L = []
for m, lab in (("standard", "Splines + regularised regression"), ("boosting", "Gradient boosting"), ("TabICL", "TabICLv2")):
    r = met[met.method == m].iloc[0]
    L.append(" & ".join([lab, num(r.log_loss, 3), num(r.auc, 3), num(r.change_error, 2), f"{num(r.same_record, 2)} [{num(r.lo, 2)}, {num(r.hi, 2)}]"]) + r" \\")
(T / "methods.tex").write_text("\n".join(L) + END)

t, q = summary(sim), summary(sr)
W = [("record explains it", "Record explains absence"), ("hidden slump", "Hidden slumps")]
L = []
for w, name in W:
    for i, (tab, m, lab) in enumerate(((t, "came back only", "Returners only"), (t, "standard", "Same record, splines"), (t, "boosting", "Same record, boosting"),
                                       (t, "TabICL", "Same record, TabICLv2"), (q, "like_late", "Late returners, boosting"))):
        a, b = tab.loc[(w, "all", m)], tab.loc[(w, "35 and over", m)]
        L.append(" & ".join([name if i == 0 else "", lab] + [num(v, 2) for r in (a, b) for v in (r["bias"], r["rmse"])][:2] + [f"{100 * a['cov']:.0f}", num(a["width"], 2)]
                            + [num(b["bias"], 2), num(b["rmse"], 2), f"{100 * b['cov']:.0f}"]) + r" \\")
    L.append(r"\addlinespace")
(T / "simulation.tex").write_text("\n".join(L[:-1]) + END)

a = rng[(rng.group == "everyone") & (rng.age == "all ages")].iloc[0]
v = {"NMeets": big(a.meets), "SeenPct": f"{100 * a.seen:.1f}", "NLate": big(a.n_late), "NBoth": big(a.n_both), "Reps": int(t.reps.min())}
for k, c in (("Usual", "usual"), ("Same", "same_record"), ("Like", "like_late"), ("Late", "late"), ("DiffSame", "diff_same"), ("DiffLate", "diff_late")):
    v[k], v[k + "Ci"] = num(a[c]), f"{num(a[c + '_lo'])} to {num(a[c + '_hi'])}"
for w, k in (("record explains it", "Rec"), ("hidden slump", "Slump")):
    for m, j in (("came back only", "Usual"), ("standard", "Std"), ("boosting", "Boost"), ("TabICL", "Tab")):
        x = t.loc[(w, "all", m)]; v[f"Bias{k}{j}"], v[f"Rmse{k}{j}"], v[f"Cov{k}{j}"] = num(x["bias"], 2), num(x["rmse"], 2), f"{100 * x['cov']:.0f}"
    for m, j in (("same_record", "RSame"), ("like_late", "RLike"), ("late", "RLate")):
        x = q.loc[(w, "all", m)]; v[f"Bias{k}{j}"], v[f"Cov{k}{j}"], v[f"Truth{k}{j}"] = num(x["bias"], 2), f"{100 * x['cov']:.0f}", num(x["truth"], 2)
(T / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in v.items()))
print("\n".join(f"{k}: {x}" for k, x in v.items()))


# the rehearsal of the registered analysis (src/confirm.py --rehearsal), run on the exploration sample
q = pd.read_csv(R / "confirm_rehearsal.csv")


def plan(name, quantity, d=1, f=1, share=0.3, **where):
    """Estimate, interval, and the half-width expected in the locked sample, which is (1 - share) / share times as large."""
    w = q[q.quantity == quantity]
    for k, x in where.items(): w = w[w[k] == x]
    w = w.iloc[0]; half = f * (w.hi - w.lo) / 2 * np.sqrt(share / (1 - share))
    p[name], p[name + "Ci"], p[name + "Half"], p[name + "Power"] = num(f * w.estimate, d), f"{num(f * w.lo, d)} to {num(f * w.hi, d)}", num(half, d), num(half * 2.8 / 1.96, d)


p = {}
plan("PlanLate", "H1 shortfall of late returners", 1, age="all ages"); plan("PlanDiff", "H2 late-returner answer minus usual", 1, age="all ages"); plan("PlanLoss", "H3 log loss, TabICLv2 minus boosting", 3)
o = pd.read_csv(R / "row_order.csv"); w = o[o.order != "sorted by lifter"]
p |= {"OrderLo": num(w.log_loss.min(), 3), "OrderHi": num(w.log_loss.max(), 3), "ChanceLo": num(100 * o.mean_chance.min(), 0), "ChanceHi": num(100 * o.mean_chance.max(), 0),
      "EstLo": num(o.same_record.min(), 2), "EstHi": num(o.same_record.max(), 2)}
with open(T / "numbers.tex", "a") as h: h.write("".join(f"\\newcommand{{\\{k}}}{{{x}}}\n" for k, x in p.items()))
