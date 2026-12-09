"""Export every manuscript and appendix table built by tables.py as CSV files (one file per table).
The manuscript itself was typeset from the same table definitions; this script only writes the cell contents.
Usage: python export_tables.py <RUN_DIR (contains cv/ and holdout/)> <BOOT_DIR> <table1.csv> <OUT_DIR>"""
import os, sys, csv
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables import tables, more_tables, theory_table

ROOT, BOOT, T1, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
T = tables(ROOT, BOOT, T1); T, A = more_tables(ROOT, BOOT, T); A["theory"] = theory_table()
for prefix, group in (("main", T), ("appendix", A)):
    for name, tab in group.items():
        if name.startswith("_") or not isinstance(tab, dict) or "rows" not in tab:
            continue
        path = os.path.join(OUT, f"{prefix}_{name}.csv")
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow([f"# {tab.get('caption', '')}"])
            w.writerows(tab["rows"])
            if tab.get("notes"):
                w.writerow([f"# Note: {tab['notes']}"])
        print(path)
