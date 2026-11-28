"""Sitting mood: leave-one-out mean of our F3 score over the other test speeches of the same sitting (source x date).
Prints group sizes, its correlation with F3 and its novelty against the measured span."""
import numpy as np, pandas as pd
from p01_span import *

tm, meta, fr = frame()
key = np.array([f"{a}|{b}" for a, b in zip(meta.source.astype(object), meta.date.astype(object))])
g = pd.Series(key).groupby(key).transform("size").to_numpy()
print("test sittings", len(np.unique(key)), "rows per sitting: median", np.median(g), "share rows in sittings >=10:", np.mean(g >= 10).round(3))
for t in ("V", "A"):
    Q = np.load(f"{HK}/shared/artifacts/push2/span_{t}.npy").astype(float)
    x = f3(t, tm); xz = zlang(x, fr)
    s = pd.Series(xz).groupby(key).transform("sum").to_numpy()
    loo = np.where(g > 1, (s - xz) / np.maximum(g - 1, 1), 0.0)
    shr = loo * (g - 1) / (g - 1 + 5.0)            # shrink small sittings toward 0
    for nm, v in (("loo", loo), ("loo_shrunk5", shr)):
        r = resid(v, Q)
        print(t, nm, "corr with F3", round(np.corrcoef(v, x)[0, 1], 3), "novelty", round(novelty(v, Q), 3),
              "| resid corr FR/EN sd", round(r[fr].std(), 3), round(r[~fr].std(), 3))
