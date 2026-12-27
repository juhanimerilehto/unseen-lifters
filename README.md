# The lifters we never see again

**How much do lifters who stop competing change what we believe about progress in strength?**

![What is assumed about missing lifters matters](paper/figures/unseen_lifters.png)

Only a third of raw full-meet results in OpenPowerlifting are followed by another one 9 to 18 months later. Lifters who came back improved by 5.5% a year. With everyone included, the figure is 6.6% or 5.4%, depending on what is assumed about those who did not.

The report is in [`paper/unseen-lifters.pdf`](paper/unseen-lifters.pdf).

> **Exploratory stage.** These results use 30% of lifters and nothing from 15 March 2020 onwards. The other 70% stay locked until the analysis plan is registered.

## Findings so far

- If a lifter's record explains who returns, corrections remove the bias. TabICLv2, a tabular foundation model, is then the most precise.
- On real lifters, TabICLv2 predicts returns less well than boosting, and its answers change with the order of the training rows. Shuffle the rows before you use it.
- If hidden slumps also drive absence, every method is wrong, and the standard correction has twice the error of making none.
- A check based on late returners finds only about half of a hidden shortfall, so the two corrected answers are scenarios, not bounds.

## Reproduce

```powershell
conda env create -f environment.yml
conda activate unseen-lifters
python src/run_all.py data/openpowerlifting_2026-12-19.parquet --quick
python src/run_all.py data/openpowerlifting_2026-12-19.parquet
```

`--quick` is a test on small samples, and its numbers mean nothing. The full run needs an NVIDIA GPU for TabICLv2 and took about 50 minutes on an RTX 4070, plus 13 minutes for the late-returner simulation. Without a GPU, add `--without-tabicl`. New results go to `src/output`, so the deposited ones stay untouched.

The registered analysis can be rehearsed on the exploration sample. It refuses the locked sample without the link of the published plan, [`PREREGISTRATION.md`](PREREGISTRATION.md):

```powershell
python src/confirm.py data/openpowerlifting_2026-12-19.parquet --rehearsal --out results_new
```

To rebuild the report's tables and numbers from the deposited results, no data or GPU needed:

```powershell
python tools/make_tables.py
cd paper
latexmk -pdf unseen-lifters.tex
```

## Contents

| Path | What it holds |
|---|---|
| `PREREGISTRATION.md` | The analysis plan, fixed before the locked data are opened |
| `src/ul_common.py` | Sample definition, split and estimators |
| `src/prepare.py` | Builds the exploration sample; refuses results from 15 March 2020 onwards |
| `src/explore.py`, `src/late_returners.py` | Estimates for real lifters |
| `src/compare_methods.py` | Which model best predicts who comes back |
| `src/simulate.py`, `src/simulate_range.py`, `src/summarise.py` | Known-answer simulations |
| `src/row_order.py` | Does TabICLv2 depend on the order of its training rows? |
| `src/confirm.py` | The registered analysis; locked until registration |
| `src/figure.py` | The figure |
| `results/` | Result files behind every number in the report |
| `tools/make_tables.py` | Writes the report's tables and quoted numbers from `results/` |
| `paper/` | LaTeX source, bibliography and PDF |
| `data/README.md` | How to get the data |

`src/output/explore.parquet`, which the scripts create, holds rows about real people. Do not share it.

## Citing and licence

See `CITATION.cff`. Code is under the MIT licence. The report, figure and result tables are under CC BY 4.0.
