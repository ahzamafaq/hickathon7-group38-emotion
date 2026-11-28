"""V_shrink2 build: x0 (push2_ext.cue_V_shrink2) -> residualise against the measured span (as p05) and every push-2 valence
direction with a recipe (V_SC, sit_V, stu2_V, V_shrink, V_verdict, V_mourn, plus V_mask if its recipe exists) -> atom
form over F3's atoms + the externals those recipes use + x0:V_shrink2 -> recipe shared/artifacts/push2/V_shrink2.json,
vector shared/artifacts/push2/directions_shrink2.parquet. No measurement CSV."""
import glob, json, os, shutil, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import kurtosis
HK = Path(os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))))
sys.path.insert(0, str(HK / "repo/src")); sys.path.insert(0, str(HK / "repo/analysis/push2"))
import final_model as fm  # noqa: E402
sys.modules.setdefault("final_model", fm)
import push2_ext as px  # noqa: E402
from p05_build import zg, lang_stats, EXT_DEF  # noqa: E402
F3P = HK / "shared/artifacts/features/final_F3_params"; FEAT = HK / "shared/artifacts/features"
OUT = HK / "shared/artifacts/push2"; PRM = OUT / "params"; SUB = HK / "shared/submissions"
PREV = ["V_SC", "sit_V", "stu2_V", "V_shrink", "V_verdict", "V_mourn", "V_mask"]

t00 = time.time()
tm = pd.read_csv(HK / "Dataset files/y_test_zero.csv", usecols=["id"]).id.to_numpy()
df = fm.read_raw(str(HK / "Dataset files/x_test_final.csv")).set_index("id").loc[tm].reset_index(); fr = fm.is_fr(df)
F3 = pd.read_csv(SUB / "group38_F3_features_final.csv")["valence_chunks_weighted_mean"].to_numpy(float)
t = time.time(); x0 = px.cue_V_shrink2(df, PRM); xs1 = px.cue_V_shrink(df, PRM); print(f"x0 {time.time() - t:.0f}s", flush=True)
# rows touched
low = df.clean_text.fillna("").astype(str).str.lower(); nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
tch = x0 != 0
for nm, m in (("FR", fr), ("EN", ~fr)):
    print(f"{nm}: touched {np.mean(tch[m]):.3f} (short {np.mean(tch[m] & (nw[m] <= 40)):.3f}, long {np.mean(tch[m] & (nw[m] > 40)):.3f}); V_shrink touched {np.mean(xs1[m] != 0):.3f}; both {np.mean(tch[m] & (xs1[m] != 0)):.3f}")
print("corr raw x0 with V_shrink x0", round(float(np.corrcoef(x0, xs1)[0, 1]), 3))
# span (as p05) + previous push-2 valence directions
_, VK, _ = fm.load_known_test()
spec = json.loads((SUB / "group38_F3_features_final.json").read_text())
VS = pd.read_parquet(FEAT / "valence_ship/directions.parquet").set_index("id").loc[tm]
rec = json.loads((FEAT / "recipe_V.json").read_text()); known = [s for s in rec["meta"]["known_shapes"] if s != "LX"]
D = pd.read_parquet(FEAT / "directions_V.parquet").set_index("id").loc[tm]
B = np.column_stack([np.column_stack([VK[s] - VK[s].mean() for s in known]),
                     np.column_stack([fm.zlang_const(VK[s], fr, lang_stats(VK[s], fr)) for s in known]), fr - fr.mean()])
Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False); cols = [Ub[:, sv > sv[0] * 1e-4]]; names = [f"known span (rank {cols[0].shape[1]})"]
for pname, fams in spec["units"]["V"].items():
    if not any(f.startswith("ext:") for f in fams):
        cols.append(zg(sum(zg(D[f].to_numpy(float)) for f in fams) / np.sqrt(len(fams)))[:, None]); names.append(pname)
cols += [zg(VS.V_L)[:, None], zg(zg(VS.V_S) + zg(VS.V_C))[:, None]]; names += ["S5: V_L", "B1: V_S + V_C (with V_L)"]
prev = {}
for n in PREV:
    f = OUT / f"{n}.json"
    if f.exists():
        r_ = json.loads(f.read_text()); prev[n] = r_
        u_ = pd.read_parquet(HK / r_["vector_parquet"]).set_index("id").loc[tm][r_["vector_column"]].to_numpy(float)
        cols.append((u_ - u_.mean())[:, None]); names.append(f"push-2 {n}")
print("previous push-2 valence directions:", list(prev))
Q, _ = np.linalg.qr(np.column_stack(cols))
ds = lang_stats(x0, fr); x = fm.zlang_const(x0, fr, ds); xc = x - x.mean()
r = xc - Q @ (Q.T @ xc); nov = float(np.sum(r ** 2) / np.sum(xc ** 2)); print(f"novelty vs span + push-2 {nov:.3f}", flush=True)
assert nov >= 0.10, "below the novelty cut"
u = zg(r)
# atom form: F3 atoms + every external the previous recipes use + x0:V_shrink2, computed by the shipped functions
P3 = json.loads((F3P / "final.json").read_text())
exts = dict(P3["V"]["externals"])
for r_ in prev.values():
    exts.update({k: v for k, v in r_["externals"].items() if k not in exts})
exts["V_shrink2"] = EXT_DEF("cue_V_shrink2", ds)
atoms = list(P3["V"]["atoms"]) + sorted({a for r_ in prev.values() for a in r_["u_from_atoms"] if a not in P3["V"]["atoms"]}) + ["x0:V_shrink2"]
CP = OUT / "check_params_shrink2"
if CP.exists():
    shutil.rmtree(CP)
shutil.copytree(F3P, CP); shutil.copytree(PRM, CP / "push2"); fm._PARAMS_DIR[0] = CP
Pk = {"fr_share_test": P3["fr_share_test"], "V": dict(families=P3["V"]["families"], known_stats=P3["V"]["known_stats"], atoms=atoms, externals=exts)}
t = time.time(); cache = {}
if any(f["columns"] is None for f in P3["V"]["families"].values()):
    cache["excl_logit"] = fm.excl_logit(df, CP)
X, an = fm.atoms(df, fr, Pk, "V", fm.known_shapes(df, fr, fm.t4c_scores(df)), cache); print(f"atoms on raw test rows {time.time() - t:.0f}s", flush=True)
c, *_ = np.linalg.lstsq(X, u, rcond=None); err = float(np.abs(X @ c - u).max()); u = X @ c
cf = {a: float(v) for a, v in zip(an, c) if abs(v) > 1e-10}
print(f"atom-form round-off {err:.2e}; corr with F3 {np.corrcoef(u, F3)[0, 1]:.1e}; max |corr| with span / push-2 {max(abs(np.corrcoef(u, q)[0, 1]) for q in Q.T):.1e}")
used = {k: v for k, v in exts.items() if f"x0:{k}" in cf}
row = dict(name="V_shrink2", target="V", novelty=round(nov, 3), corr_x0_V_shrink=round(float(np.corrcoef(x0, xs1)[0, 1]), 3),
           touched_FR=round(float(np.mean(tch[fr])), 3), touched_EN=round(float(np.mean(tch[~fr])), 3),
           corr_F3_FR=round(float(np.corrcoef(x0[fr], F3[fr])[0, 1]), 3), corr_F3_EN=round(float(np.corrcoef(x0[~fr], F3[~fr])[0, 1]), 3),
           sd_FR=round(float(u[fr].std()), 3), sd_EN=round(float(u[~fr].std()), 3), kurt=round(float(kurtosis(u, fisher=False)), 2), max_abs=round(float(np.abs(u).max()), 2))
print(row)
recipe = dict(name="V_shrink2", target="V", vector_parquet="shared/artifacts/push2/directions_shrink2.parquet", vector_column="V_shrink2",
              u_stats_test=[float(u.mean()), float(u.std())], u_from_atoms=cf, externals=used, families={}, rebuild_max_err=err,
              novelty_vs_measured=nov, orthogonal_to=names, stats=row, lists="shared/artifacts/push2/params/shrink2.json",
              source="analysis/push2/p12_shrink2_build.py (x0 push2_ext.cue_V_shrink2, lists p11_shrink2_lists.py)")
pd.DataFrame({"id": tm, "V_shrink2": u}).to_parquet(OUT / "directions_shrink2.parquet", index=False)
# rebuild through the recipe on the raw test rows (fresh cache, only the recipe's atoms), then the 10,000-row sample
def rebuild(frame):
    frr = fm.is_fr(frame); cache_ = {}
    if any(f["columns"] is None for f in P3["V"]["families"].values()):
        cache_["excl_logit"] = fm.excl_logit(frame, CP)
    Pr = {"fr_share_test": P3["fr_share_test"], "V": dict(families=P3["V"]["families"], known_stats=P3["V"]["known_stats"],
          atoms=list(cf), externals={**P3["V"]["externals"], **used})}
    Xr, _ = fm.atoms(frame, frr, Pr, "V", fm.known_shapes(frame, frr, fm.t4c_scores(frame)), cache_)
    return Xr @ np.array(list(cf.values()))
t = time.time(); e = float(np.abs(rebuild(df) - u).max()); recipe["rebuild_raw_test_max_err"] = e
print(f"rebuild from the raw test CSV max err {e:.2e} ({time.time() - t:.0f}s)")
t = time.time(); smp = fm.read_raw(str(HK / "Dataset files/sample_x_test.csv")); rs = rebuild(smp); ts = time.time() - t
recipe["sample_check"] = dict(rows=len(smp), seconds=round(ts, 1), nan=int(np.isnan(rs).sum()), mean=float(rs.mean()), sd=float(rs.std()))
print(f"sample {len(smp)} rows {ts:.1f}s NaN {int(np.isnan(rs).sum())}")
(OUT / "V_shrink2.json").write_text(json.dumps(recipe, indent=1))
print(f"total {time.time() - t00:.0f}s")
