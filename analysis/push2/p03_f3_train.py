"""F3 (the uploaded final model, params shared/artifacts/features/final_F3_params) on the 869,896 train rows, in chunks.
Writes shared/artifacts/push2/f3_train.parquet (id, source, date, V, A). Also checks the same code on the test rows'
sample against the F3 file."""
import os, sys, time
import numpy as np, pandas as pd
from pathlib import Path
HK = Path(os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))))
sys.path.insert(0, str(HK / "repo/src"))
import final_model as fm
sys.modules.setdefault("final_model", fm)
PAR = HK / "shared/artifacts/features/final_F3_params"
OUT = HK / "shared/artifacts/push2"; OUT.mkdir(parents=True, exist_ok=True)


def prep(df):
    num = [c for c in df.columns if c not in ("id", "clean_text", "date", "source")]
    df = pd.concat([df.drop(columns=num), df[num].astype(np.float32)], axis=1)
    df["year"] = pd.to_numeric(df["date"].astype(str).str[:4], errors="coerce")
    return df


t0 = time.time()
smp = fm.read_raw(str(HK / "Dataset files/sample_x_test.csv"))
v, a = fm.predict(smp, PAR)
print("sample (10,000 train rows) predicted", f"{time.time()-t0:.1f}s", "V", v.mean().round(4), "A", a.mean().round(4), flush=True)
parts = []
for i, ch in enumerate(pd.read_csv(HK / "Dataset files/x_train_final.csv", chunksize=100_000)):
    t = time.time(); ch = prep(ch).reset_index(drop=True)
    v, a = fm.predict(ch, PAR)
    parts.append(pd.DataFrame({"id": ch.id.to_numpy(np.int64), "source": ch.source.astype(str).to_numpy(), "date": ch.date.astype(str).to_numpy(), "V": v, "A": a}))
    print(f"chunk {i}: {len(ch)} rows {time.time()-t:.1f}s; NaN {np.isnan(v).sum()+np.isnan(a).sum()}", flush=True)
df = pd.concat(parts, ignore_index=True); df.to_parquet(OUT / "f3_train.parquet", index=False)
print("done", len(df), f"{time.time()-t0:.0f}s", df[["V", "A"]].describe().loc[["mean", "std"]].round(4).to_dict())
