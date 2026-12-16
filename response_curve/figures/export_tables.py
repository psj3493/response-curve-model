"""Write every table of the manuscript and Multimedia Appendix 1 as a CSV file (Table1.csv, ..., TableS13.csv).

Usage: python export_tables.py RUN_DIR BOOT_DIR TABLE1_CSV OUT
"""

import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tables import build

ROOT, BOOT, T1, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)
for label, tab in build(ROOT, BOOT, T1).items():
    path = os.path.join(OUT, f'{label}.csv')
    with open(path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow([f'# {label.replace("Table", "Table ")}. {tab["caption"]}'])
        w.writerows(tab['rows'])
        if tab['note']:
            w.writerow([f'# Note: {tab["note"]}'])
    print(path)
