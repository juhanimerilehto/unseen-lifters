"""Converts an OpenPowerlifting CSV export to the Parquet layout that the scripts read.

    python tools/csv_to_parquet.py openpowerlifting.csv data/openpowerlifting.parquet
"""
import sys
import duckdb

NUM = ["Age", "BodyweightKg", "TotalKg", "Dots", "Wilks", "Glossbrenner", "Goodlift"] + [
    f"{l}{i}Kg" for l in ("Squat", "Bench", "Deadlift") for i in (1, 2, 3, 4)] + [f"Best3{l}Kg" for l in ("Squat", "Bench", "Deadlift")]
c = duckdb.connect()
c.execute("create table t as select * from read_csv(?, header=true, all_varchar=true)", [sys.argv[1]])
cols = [r[0] for r in c.execute("describe t").fetchall()]
expr = [f'try_cast("{k}" as double) as "{k}"' if k in NUM else f'("{k}" = \'Yes\') as "{k}"' if k in ("Tested", "Sanctioned")
        else f'cast("{k}" as date) as "{k}"' if k == "Date" else f'"{k}"' for k in cols]
c.execute(f"copy (select {', '.join(expr)} from t) to '{sys.argv[2]}' (format parquet, compression zstd)")
print(c.execute(f"select count(*) from '{sys.argv[2]}'").fetchone()[0], "rows")
