"""python prepare.py openpowerlifting_2026-12-19.parquet explore.parquet     (30% of lifters, nothing after 14 March 2020)"""
import sys

from ul_common import build

d = build(sys.argv[1])
d.to_parquet(sys.argv[2], index=False)
print(f"{len(d):,} index meets, {d.id.nunique():,} lifters, {d.seen.mean():.1%} came back in 9 to 18 months")
