"""Mask / char view students build (p11_mask_student.py models) -> residualised against the measured span (as p05 and
p10) and every push-2 direction already in files (V: V_SC, sit_V, stu2_V, V_shrink, V_verdict, V_mourn; A: sit_A, stu_A,
stu2_A, A_conflict, A_proc, A_mourn) -> Gram-Schmidt in ORDER -> recipes in the external-direction contract (atom
form) -> end-to-end rebuild from the raw test CSV and timing on the 10,000-row sample. Writes
shared/artifacts/push2/directions_mask.parquet, shared/artifacts/push2/<name>.json, novelty_table_mask.json."""
import json, os, shutil, sys, time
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
NEWX = {"V_mask": ("V", "student_V_mask"), "V_char": ("V", "student_V_char"), "A_mask": ("A", "student_A_mask")}
ORDER = {"V": ["V_mask", "V_char"], "A": ["A_mask"]}
PREV = {"V": ["V_SC", "sit_V", "stu2_V", "V_shrink", "V_verdict", "V_mourn"],
        "A": ["sit_A", "stu_A", "stu2_A", "A_conflict", "A_proc", "A_mourn"]}
PREV_X0 = {"sit_V": "sitting_V", "stu2_V": "student_V_full", "sit_A": "sitting_A", "stu_A": "student_A_skel", "stu2_A": "student_A_full",
           "V_shrink": "cue_V_shrink", "V_verdict": "cue_V_verdict", "V_mourn": "cue_V_mourn",
           "A_conflict": "cue_A_conflict", "A_proc": "cue_A_proc", "A_mourn": "cue_A_mourn"}


def main():
    t00 = time.time()
    tm = pd.read_csv(HK / "Dataset files/y_test_zero.csv", usecols=["id"]).id.to_numpy()
    df = fm.read_raw(str(HK / "Dataset files/x_test_final.csv")).set_index("id").loc[tm].reset_index(); fr = fm.is_fr(df)
    f3 = pd.read_csv(SUB / "group38_F3_features_final.csv"); F3 = {k: f3[fm.COL[k]].to_numpy(float) for k in ("V", "A")}
    t = time.time()
    X0 = {nm: np.asarray(getattr(px, fn)(df, PRM), float) for nm, (_, fn) in NEWX.items()}
    X0p = {nm: np.asarray(getattr(px, fn)(df, PRM), float) for nm, fn in PREV_X0.items()}
    print(f"x0 (new + previous push-2) on test rows {time.time() - t:.0f}s", flush=True)
    for nm in NEWX:   # shipped x0 = the cross-fitted training prediction (same fold models, same features)
        tr = np.load(OUT / f"stu_{NEWX[nm][0]}_{nm.split('_')[1]}.npy")
        print(f"{nm}: shipped x0 vs training prediction max |diff| {np.abs(X0[nm] - tr).max():.2e}, corr {np.corrcoef(X0[nm], tr)[0, 1]:.6f}", flush=True)
    P3 = json.loads((F3P / "final.json").read_text()); fm._PARAMS_DIR[0] = F3P
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df)); cache = {}
    if any(f["columns"] is None for k in ("V", "A") for f in P3[k]["families"].values()):
        cache["excl_logit"] = fm.excl_logit(df, F3P)
    XA, NA = {}, {}
    for k in ("V", "A"):
        XA[k], NA[k] = fm.atoms(df, fr, P3, k, ks, cache)
    # measured span: identical construction to p05_build.py
    _, VK, AK = fm.load_known_test(); K = {"V": VK, "A": AK}
    spec = json.loads((SUB / "group38_F3_features_final.json").read_text())
    VS = pd.read_parquet(FEAT / "valence_ship/directions.parquet").set_index("id").loc[tm]
    AN = pd.read_parquet(FEAT / "arousal_next/directions.parquet").set_index("id").loc[tm]
    DP = pd.concat([pd.read_parquet(OUT / "directions.parquet").set_index("id").loc[tm],
                    pd.read_parquet(OUT / "directions_cue.parquet").set_index("id").loc[tm]], axis=1)
    out, recipes, table = {}, {}, []
    for k in ("V", "A"):
        rec = json.loads((FEAT / f"recipe_{k}.json").read_text()); known = [s for s in rec["meta"]["known_shapes"] if s != "LX"]
        D = pd.read_parquet(FEAT / f"directions_{k}.parquet").set_index("id").loc[tm]
        B = np.column_stack([np.column_stack([K[k][s] - K[k][s].mean() for s in known]),
                             np.column_stack([fm.zlang_const(K[k][s], fr, lang_stats(K[k][s], fr)) for s in known]), fr - fr.mean()])
        Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False); cols = [Ub[:, sv > sv[0] * 1e-4]]
        names = [f"known span (rank {cols[0].shape[1]})"]
        for pname, fams in spec["units"][k].items():
            if not any(f.startswith("ext:") for f in fams):
                cols.append(zg(sum(zg(D[f].to_numpy(float)) for f in fams) / np.sqrt(len(fams)))[:, None]); names.append(pname)
        if k == "V":
            cols += [zg(VS.V_L)[:, None], zg(zg(VS.V_S) + zg(VS.V_C))[:, None]]; names += ["S5: V_L", "B1: V_S + V_C (with V_L)"]
        else:
            cols += [zg(AN.A_P2split)[:, None], zg(zg(AN.A_negV) + zg(AN.A_absV))[:, None]]; names += ["S5: A_P2split", "B1: A_negV + A_absV (with A_P2split)"]
        prev_u = [DP[n].to_numpy(float) for n in PREV[k]]
        Q, _ = np.linalg.qr(np.column_stack(cols + [u[:, None] - u.mean() for u in prev_u]))
        names += [f"push-2 {n}" for n in PREV[k]]
        prev_rec = {n: json.loads((OUT / f"{n}.json").read_text()) for n in PREV[k]}
        prev_x0 = [(n, fm.zlang_const(X0p[n], fr, prev_rec[n]["externals"][n]["d_stats_test"])) for n in PREV[k] if n in X0p]
        for n, c in prev_x0:
            assert prev_rec[n]["externals"][n]["d_stats_test"] == lang_stats(X0p[n], fr), n
        kept_u, kept_x0 = [], []
        for nm in ORDER[k]:
            ds = lang_stats(X0[nm], fr); x = fm.zlang_const(X0[nm], fr, ds); xc = x - x.mean()
            r = xc - Q @ (Q.T @ xc); nov = float(np.sum(r ** 2) / np.sum(xc ** 2))
            for v in kept_u:
                r = r - (v @ r) / (v @ v) * v
            nov_gs = float(np.sum(r ** 2) / np.sum(xc ** 2))
            row = dict(name=nm, target=k, novelty=round(nov, 3), novelty_after_GS=round(nov_gs, 3),
                       corr_F3_FR=round(float(np.corrcoef(X0[nm][fr], F3[k][fr])[0, 1]), 3),
                       corr_F3_EN=round(float(np.corrcoef(X0[nm][~fr], F3[k][~fr])[0, 1]), 3),
                       corr_x0_VS=round(float(np.corrcoef(x, VS.V_S)[0, 1]), 3), support_FR=round(float(np.mean(X0[nm][fr] != np.median(X0[nm][fr]))), 3),
                       support_EN=round(float(np.mean(X0[nm][~fr] != np.median(X0[nm][~fr]))), 3))
            if nov_gs < 0.10:
                row["kept"] = False; table.append(row); print("DROP", row, flush=True); continue
            u = zg(r); kept_x0.append((nm, x))
            row.update(kept=True, sd_FR=round(float(u[fr].std()), 3), sd_EN=round(float(u[~fr].std()), 3),
                       kurt=round(float(kurtosis(u, fisher=False)), 2), max_abs=round(float(np.abs(u).max()), 2))
            table.append(row); print(row, flush=True)
            an = list(NA[k]) + [f"x0:{n}" for n, _ in prev_x0] + [f"x0:{n}" for n, _ in kept_x0]
            X = np.column_stack([XA[k]] + [c for _, c in prev_x0] + [c for _, c in kept_x0])
            c, *_ = np.linalg.lstsq(X, u, rcond=None); err = float(np.abs(X @ c - u).max())
            u = X @ c; kept_u.append(u - u.mean()); out[nm] = u
            cf = {a: float(v) for a, v in zip(an, c) if abs(v) > 1e-10}
            exts = {n: P3[k]["externals"][n] for n in P3[k]["externals"] if f"x0:{n}" in cf}
            for n in prev_rec:
                exts.update({e: v for e, v in prev_rec[n]["externals"].items() if f"x0:{e}" in cf and e not in exts})
            exts.update({n: EXT_DEF(NEWX[n][1], lang_stats(X0[n], fr)) for n, _ in kept_x0 if f"x0:{n}" in cf})
            recipes[nm] = dict(name=nm, target=k, vector_parquet="shared/artifacts/push2/directions_mask.parquet", vector_column=nm,
                               u_stats_test=[float(u.mean()), float(u.std())], u_from_atoms=cf, externals=exts, families={},
                               rebuild_max_err=err, novelty_vs_measured=nov, novelty_after_GS=nov_gs,
                               orthogonal_to=names + [n for n in ORDER[k][:ORDER[k].index(nm)] if n in out], stats=row,
                               models=f"shared/artifacts/push2/params/stu_{k}_{nm.split('_')[1]}_<lang>.npz (+ lexmask_hashes.npz for mask)",
                               source="analysis/push2/p12_mask_build.py (models p11_mask_student.py, x0 in src/push2_ext.py)")
        nk = [n for n in out if recipes[n]["target"] == k]
        if len(nk) > 1:
            M = np.corrcoef(np.column_stack([out[n] for n in nk]).T); print(f"{k}: mutual max |corr| {np.abs(M - np.eye(len(nk))).max():.2e}")
        mx = max(abs(float(np.corrcoef(out[n], q)[0, 1])) for n in nk for q in Q.T)
        print(f"{k}: max |corr| with a span / push-2 basis vector {mx:.2e}; with F3 {max(abs(np.corrcoef(out[n], F3[k])[0, 1]) for n in nk):.2e}", flush=True)
    pd.DataFrame({"id": tm, **out}).to_parquet(OUT / "directions_mask.parquet", index=False)
    # end-to-end rebuild (raw test CSV) and the 10,000-row sample
    CP = OUT / "check_params_mask"
    if CP.exists():
        shutil.rmtree(CP)
    shutil.copytree(F3P, CP); shutil.copytree(PRM, CP / "push2"); fm._PARAMS_DIR[0] = CP

    def rebuild(frame):
        frr = fm.is_fr(frame); ks_ = fm.known_shapes(frame, frr, fm.t4c_scores(frame)); cache_ = {}
        if any(f["columns"] is None for k in ("V", "A") for f in P3[k]["families"].values()):
            cache_["excl_logit"] = fm.excl_logit(frame, CP)
        res = {}
        for nm, rc in recipes.items():
            k = rc["target"]
            Pk = {"fr_share_test": P3["fr_share_test"], k: dict(families=P3[k]["families"], known_stats=P3[k]["known_stats"],
                  atoms=list(rc["u_from_atoms"]), externals={**P3[k]["externals"], **rc["externals"]})}
            Xk, _ = fm.atoms(frame, frr, Pk, k, ks_, cache_); res[nm] = Xk @ np.array(list(rc["u_from_atoms"].values()))
        return res
    fm._T4C_MEMO.clear() if hasattr(fm, "_T4C_MEMO") else None
    t = time.time(); rb = rebuild(df)
    for nm in recipes:
        e = float(np.abs(rb[nm] - out[nm]).max()); recipes[nm]["rebuild_raw_test_max_err"] = e
        print(f"{nm}: rebuild from the raw test CSV max err {e:.2e} (atom-fit round-off {recipes[nm]['rebuild_max_err']:.2e})")
    print(f"rebuild on all test rows {time.time() - t:.0f}s")
    t = time.time(); smp = fm.read_raw(str(HK / "Dataset files/sample_x_test.csv")); rs = rebuild(smp); ts = time.time() - t
    for nm in recipes:
        recipes[nm]["sample_check"] = dict(rows=len(smp), seconds_all_mask_directions=round(ts, 1), nan=int(np.isnan(rs[nm]).sum()),
                                           mean=float(rs[nm].mean()), sd=float(rs[nm].std()))
    print(f"sample {len(smp)} rows, all mask directions (incl. every previous push-2 x0 they use) {ts:.1f}s; NaN {sum(int(np.isnan(v).sum()) for v in rs.values())}")
    json.dump(table, open(OUT / "novelty_table_mask.json", "w"), indent=1)
    for nm, rc in recipes.items():
        (OUT / f"{nm}.json").write_text(json.dumps(rc, indent=1))
    print(f"total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
