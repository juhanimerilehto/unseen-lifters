"""python figure.py range_table.csv simulation_range.csv unseen_lifters.png"""
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ANSWERS = [("usual", "Usual answer: only those\nwho came back", "#6B6B6B", "o"),
           ("same_record", "Corrected: missing lifters are like others\nwith the same record", "#0B63B5", "s"),
           ("like_late", "Corrected: missing lifters fall short\nas late returners did", "#B8500B", "D")]
AGES = [("under 23", "Under 23"), ("23-34", "23 to 34"), ("35-49", "35 to 49"), ("50 and over", "50 and over")]
WORLDS = [("record explains it", "Record\nexplains\nabsence"), ("hidden slump", "Hidden\nslumps cause\nabsence")]


def draw(real, sim):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.05, 3.7), width_ratios=[1.45, 1], layout="constrained")
    r = real[real.group == "everyone"].set_index("age")
    s = sim[sim["group"] == "all"].assign(err=lambda x: x.est - x.truth)
    for i, (key, label, colour, mark) in enumerate(ANSWERS):
        x = np.arange(4) + (i - 1) * 0.2
        v = r.loc[[k for k, _ in AGES]]
        a.errorbar(x, v[key], yerr=[v[key] - v[key + "_lo"], v[key + "_hi"] - v[key]], fmt=mark, color=colour, ms=5,
                   capsize=2, lw=1.2, label=label)
        for j, (w, _) in enumerate(WORLDS):
            e = s[(s.world == w) & (s.method == key)].err
            b.errorbar(j + (i - 1) * 0.2, e.mean(), yerr=[[e.mean() - e.quantile(.025)], [e.quantile(.975) - e.mean()]],
                       fmt=mark, color=colour, ms=5, capsize=2, lw=1.2)
    for ax in (a, b):
        ax.axhline(0, color="black", lw=.8, zorder=0)
        ax.spines[["top", "right"]].set_visible(False)
    a.set(xticks=range(4), xlim=(-.5, 3.5), ylim=(-.6, 11), ylabel="Change in total (% a year)", xlabel="Age (years)")
    a.set_xticklabels([t for _, t in AGES])
    a.set_title("Real lifters: the answer depends on who is missing", loc="left")
    b.set(xticks=[0, 1], xlim=(-.5, 1.5), ylim=(-1.8, 3.4), ylabel="Error against the known truth (% a year)")
    b.set_xticklabels([t for _, t in WORLDS])
    b.set_title("Made-up quitting: who gets it right?", loc="left")
    fig.legend(*a.get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False, columnspacing=1.2, handletextpad=.4)
    return fig


if __name__ == "__main__":
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5, "xtick.labelsize": 8, "ytick.labelsize": 8})
    draw(pd.read_csv(sys.argv[1]), pd.read_csv(sys.argv[2])).savefig(sys.argv[3], dpi=300)
