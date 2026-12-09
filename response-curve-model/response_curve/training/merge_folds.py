"""Concatenate the predictions.csv files of the k cross-validation folds into one predictions.csv
(every participant appears in exactly one test fold, so the merged file holds out-of-sample predictions for all participants).
Usage: python merge_folds.py <out_dir> <fold_dir_1> [<fold_dir_2> ...]"""
import sys, pandas as pd
from pathlib import Path

out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
P = pd.concat([pd.read_csv(Path(d) / "predictions.csv") for d in sys.argv[2:]], ignore_index=True)
P.to_csv(out / "predictions.csv", index=False)
print(f"{len(sys.argv) - 2} folds, {P.participant.nunique()} participants, {len(P)} rows -> {out / 'predictions.csv'}")
