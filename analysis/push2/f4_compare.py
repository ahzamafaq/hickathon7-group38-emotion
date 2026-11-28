"""Max |a - b| per target between two prediction files, matched by id.

    python analysis/push2/f4_compare.py <predictions csv> <final csv>
"""
import sys

import numpy as np
import pandas as pd

a = pd.read_csv(sys.argv[1]).set_index("id")
b = pd.read_csv(sys.argv[2]).set_index("id").loc[a.index]
for c in a.columns:
    print(f"{c}: {len(a):,} rows, max |a - b| {np.abs(a[c].to_numpy() - b[c].to_numpy()).max():.2e}")
