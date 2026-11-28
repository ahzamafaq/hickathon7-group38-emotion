"""Screen: procedural-text shrink for valence. In procedural boilerplate the lexicon deviation is mostly noise, so
x = -p * zK pulls those rows toward the language mean (p = procedure presence, zK = our known lexicon blend z per
language). Novelty vs span + push2 directions."""
import json, os, sys
import numpy as np, pandas as pd
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, f"{HK}/repo/src"); sys.path.insert(0, f"{HK}/repo/analysis/push2")
import final_model as fm
sys.modules.setdefault("final_model", fm)
import push2_ext as px
from p01_span import frame, resid, novelty, zlang
OUT = f"{HK}/shared/artifacts/push2"; CV = f"{OUT}/cue_v2"
tm, meta, fr = frame()
P = json.load(open(f"{CV}/cue_v2.json"))
tx = pd.read_parquet(f"{HK}/shared/cache/test_text.parquet"); tx["id"] = tx.id.astype(np.int64)
df = pd.DataFrame({"clean_text": tx.set_index("id").loc[tm].clean_text.to_numpy(), "source": meta.source.to_numpy()})
dens = px.cue_sides(df, P["families"]["A_proc"], P["lists"])["low"]
low = df.clean_text.fillna("").str.lower(); nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
import joint_plan as jp
_, V, _ = jp.load()
K = zlang(0.101 * zlang(V["raw"], fr) + 0.262 * zlang(V["T4c"], fr) + 0.066 * zlang(V["PL"], fr), fr)
f3 = pd.read_csv(f"{HK}/shared/submissions/group38_F3_features_final.csv").iloc[:, 1].to_numpy()
Q = np.load(f"{OUT}/span_V.npy").astype(float)
D = pd.read_parquet(f"{OUT}/directions.parquet").set_index("id").loc[tm]
Qx, _ = np.linalg.qr(np.column_stack([Q] + [D[c].to_numpy(float) - D[c].mean() for c in ("V_SC", "sit_V", "stu2_V")]))
st = P["stats"]["A_proc"]["low"]; zp = px.cue_transform(dens, fr, st)
for nm, p in (("binary any cue", (dens > 0).astype(float)), ("binary, <=40 words", ((dens > 0) & (nw <= 40)).astype(float)),
              ("z density (clip at 0)", np.clip(zp, 0, None)), ("density share (cue words / words, capped 1)", np.clip(dens, 0, 1))):
    for kn, k in (("K blend", K), ("F3", zlang(f3, fr))):
        x = -p * k
        print(f"{nm:45s} x {kn:8s}: support FR/EN {np.mean(p[fr] > 0):.3f}/{np.mean(p[~fr] > 0):.3f} novelty {novelty(x, Qx):.3f} corr F3 {np.corrcoef(x, f3)[0, 1]:+.3f}")
