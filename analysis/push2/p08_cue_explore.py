"""Cue v2, step 1: fit the side transforms on the test rows (params cue_v2.json), compute x0 with the shipped
functions, and screen novelty against the measured span + the push-2 directions (quick superset span from p01 plus
directions.parquet). Also reports overlap with C (V_C) and support."""
import json, os, sys, time
import numpy as np, pandas as pd
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")))
sys.path.insert(0, f"{HK}/repo/src"); sys.path.insert(0, f"{HK}/repo/analysis/push2")
import final_model as fm
sys.modules.setdefault("final_model", fm)
import push2_ext as px
from p01_span import frame, resid, novelty, zlang

OUT = f"{HK}/shared/artifacts/push2"; CV = f"{OUT}/cue_v2"
L = json.load(open(f"{CV}/cue_v2_lists.json"))
tm, meta, fr = frame()
tx = pd.read_parquet(f"{HK}/shared/cache/test_text.parquet"); tx["id"] = tx.id.astype(np.int64)
df = pd.DataFrame({"id": tm, "clean_text": tx.set_index("id").loc[tm].clean_text.to_numpy(), "source": meta.source.to_numpy(), "date": meta.date.to_numpy()})
stats, X0, sup = {}, {}, {}
for fam, spec in L["families"].items():
    t = time.time(); sides = px.cue_sides(df, spec, L["lists"]); stats[fam] = {}
    for s, x in sides.items():
        nz = x[x > 0]; q = float(np.median(nz)); y = np.log1p(x / q)
        mu_sd = {lg: [float(y[m].mean()), float(y[m].std()) or 1.0] for lg, m in (("FR", fr), ("EN", ~fr))}
        stats[fam][s] = dict(q=q, mu_sd=mu_sd, support_FR=float((x[fr] > 0).mean()), support_EN=float((x[~fr] > 0).mean()))
    print(fam, f"{time.time() - t:.0f}s", {s: (round(v["support_FR"], 3), round(v["support_EN"], 3)) for s, v in stats[fam].items()}, flush=True)
json.dump(dict(lists=L["lists"], families=L["families"], stats=stats, match=L["match"]), open(f"{CV}/cue_v2.json", "w"), indent=1, ensure_ascii=False)
for fam in L["families"]:
    X0[fam] = px._cue_x0(df, CV, fam)
np.savez(f"{CV}/x0_test.npz", **X0)
D = pd.read_parquet(f"{OUT}/directions.parquet").set_index("id").loc[tm]
VS = pd.read_parquet(f"{HK}/shared/artifacts/features/valence_ship/directions.parquet").set_index("id").loc[tm]
f3 = pd.read_csv(f"{HK}/shared/submissions/group38_F3_features_final.csv")
for k in ("V", "A"):
    Q = np.load(f"{OUT}/span_{k}.npy").astype(float)
    prev = [D[c].to_numpy(float) for c in D.columns if c.endswith(f"_{k}") or c == f"{k}_SC"]
    Qx, _ = np.linalg.qr(np.column_stack([Q] + [p - p.mean() for p in prev]))
    for fam in [f for f in L["families"] if f.startswith(k)]:
        x = zlang(X0[fam], fr); r = resid(x, Qx)
        cC = np.corrcoef(x, VS.V_C)[0, 1]
        print(f"{fam}: novelty vs span+push2 {novelty(x, Qx):.3f} | corr with C {cC:+.3f} | corr F3 FR/EN {np.corrcoef(x[fr], f3.iloc[:, 1 if k == 'V' else 2][fr])[0, 1]:+.3f} / {np.corrcoef(x[~fr], f3.iloc[:, 1 if k == 'V' else 2][~fr])[0, 1]:+.3f} | resid sd FR/EN {r[fr].std():.3f} / {r[~fr].std():.3f}")
