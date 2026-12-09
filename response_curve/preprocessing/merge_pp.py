"""Merge the per-participant pickles from run_preprocess_zip.py into one Excel workbook (ALL_participants_1h.xlsx),
one training array file (dataset_1h.npz) and a QC table (QC_participants.csv).
Usage: python merge_pp.py <preprocessing code dir> <pkl dir> <OUT>"""
import sys, pickle, glob, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, sys.argv[1]); import preprocess_multibin as pm
PK, OUT = Path(sys.argv[2]), Path(sys.argv[3]); OUT.mkdir(parents=True, exist_ok=True)
R = [pickle.load(open(f, "rb")) for f in sorted(glob.glob(str(PK / "*.pkl")))]
R.sort(key=lambda r: r["k"])
code = {r["k"]: r["name"].split("_")[0] for r in R}
def addp(df):
    df = df.copy(); df.insert(1, "participant", df["id"].map(code)); return df
inp = pd.concat([addp(r["steps"][1]) for r in R], ignore_index=True)
yt = pd.concat([addp(r["next7"]) for r in R], ignore_index=True)
qc = pd.DataFrame([r["qc"] for r in R]); qc.insert(0, "participant", qc.pop("participant").str.split("_").str[0]); qc.insert(0, "id", qc.pop("id"))
var = pm.variables_sheet({r["k"]: r["name"][:-4] for r in R})
pm.write_excel(OUT / "ALL_participants_1h.xlsx", {"Variables": var, "Input_1h": inp, "Y_target": yt, "QC": qc})
pm.save_npz(OUT, [r["steps"] for r in R], [r["target"] for r in R], [r["name"][:-4] for r in R])
qc.to_csv(OUT / "QC_participants.csv", index=False, encoding="utf-8-sig")
print(inp.shape, yt.shape)
