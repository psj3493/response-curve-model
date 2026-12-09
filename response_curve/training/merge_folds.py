"""Merge the test predictions of all cross-validation folds.

Usage: python merge_folds.py OUT FOLD_DIR [FOLD_DIR ...]
"""

import sys
from pathlib import Path

import pandas as pd

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
P = pd.concat([pd.read_csv(Path(d) / 'predictions.csv') for d in sys.argv[2:]], ignore_index=True)
P.to_csv(out / 'predictions.csv', index=False)
print(
    f'{len(sys.argv) - 2} folds, {P.participant.nunique()} participants, {len(P)} rows -> {out / "predictions.csv"}'
)
