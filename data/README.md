# Data

The study uses the [OpenPowerlifting](https://www.openpowerlifting.org) export of 19 December 2026, which its maintainers place in the public domain. It holds 4,100,791 results.

The file is not in this repository: at 114 MB it exceeds GitHub's limit, and it lists real people by name. Put it here as `openpowerlifting_2026-12-19.parquet`.

| | |
|---|---|
| SHA-256 of the Parquet file | `16f485eabad570f9bac5f94687ed70d00ffdca48c7476467129250e6cb36634f` |
| Source revision | `openpowerlifting-2026-12-19-ff7206c5.csv` |

OpenPowerlifting's download link always gives the newest export. A newer file also works, since the scripts use only meets before 15 March 2020, but later corrections to old results can shift the numbers slightly. To convert a CSV export:

```powershell
python tools/csv_to_parquet.py openpowerlifting.csv data/openpowerlifting.parquet
```

Then add `--any-export` to `run_all.py`, because the file's hash will differ even when its contents match. Converting the original CSV of 19 December 2026 this way gave exactly the same exploration sample.
