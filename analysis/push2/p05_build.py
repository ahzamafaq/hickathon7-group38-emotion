"""Push-2 build: candidate directions -> residualised against the measured span -> Gram-Schmidt -> shippable recipes.

Measured span per target (everything whose correlation with the target the leaderboard gave us, as the shipped model
computes it): the known span (raw, T4c, PL centred + each z per language + language), the probe units of F3 (V: P1-P4
groups; A: P2-P4 groups, rebuilt from directions_<T>.parquet exactly as final_model.export does), and the external units
(V: V_L alone (S5) and the B1 bundle, i.e. span{V_L, V_S + V_C}; A: A_P2split alone (S5) and the B1 bundle, i.e.
span{A_P2split, A_negV + A_absV}). F3 lies in this span (checked).
Candidates, Gram-Schmidt in this order:
  V: V_SC (V_S - V_C) / sqrt2, sit_V (sitting mood), stu2_V (full-text student)
  A: sit_A, stu_A (skeleton student), stu2_A (full-text student)
A candidate with novelty after Gram-Schmidt < 0.10 is dropped. Each kept direction u (unit variance, test rows) gets a
recipe JSON in the external-direction contract (u = sum c_a atom_a, atoms = F3's atoms + the new x0 scores), written
to shared/artifacts/push2/<name>.json, and u is rebuilt end to end from the raw test CSV (final_model.atoms +
push2_ext) and timed on the 10,000-row sample.
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

HK = Path(os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))))
sys.path.insert(0, str(HK / "repo/src"))
import final_model as fm  # noqa: E402
sys.modules.setdefault("final_model", fm)
import push2_ext as px  # noqa: E402

F3P = HK / "shared/artifacts/features/final_F3_params"
FEAT = HK / "shared/artifacts/features"
OUT = HK / "shared/artifacts/push2"; PRM = OUT / "params"; PRM.mkdir(parents=True, exist_ok=True)
SUB = HK / "shared/submissions"
COL = fm.COL
R3 = {"V": 0.566, "A": 0.682}
NEWX = {"sit_V": ("V", "sitting_V"), "stu2_V": ("V", "student_V_full"), "sit_A": ("A", "sitting_A"),
        "stu_A": ("A", "student_A_skel"), "stu2_A": ("A", "student_A_full")}
ORDER = {"V": ["V_SC", "sit_V", "stu2_V"], "A": ["sit_A", "stu_A", "stu2_A"]}
EXT_DEF = lambda fn, ds: dict(module="push2_ext", function=fn, params_subdir="push2",
                              params_src="shared/artifacts/push2/params", d_stats_test=ds)


def zg(x):
    x = np.asarray(x, float); return (x - x.mean()) / x.std()


def lang_stats(x, fr):
    return {"FR": [float(x[fr].mean()), float(x[fr].std())], "EN": [float(x[~fr].mean()), float(x[~fr].std())]}


def main():
    t00 = time.time()
    tm = pd.read_csv(HK / "Dataset files/y_test_zero.csv", usecols=["id"]).id.to_numpy()
    t = time.time(); df = fm.read_raw(str(HK / "Dataset files/x_test_final.csv"))
    df = df.set_index("id").loc[tm].reset_index(); fr = fm.is_fr(df)
    print(f"read test CSV {time.time() - t:.0f}s", flush=True)
    f3 = pd.read_csv(SUB / "group38_F3_features_final.csv"); assert (f3.id.to_numpy() == tm).all()
    F3 = {k: f3[COL[k]].to_numpy(float) for k in ("V", "A")}

    # ---- params: sitting tables (from F3 on the train rows) and the student fold models
    tr = pd.read_parquet(OUT / "f3_train.parquet"); trfr = tr.source.isin(fm.FR_SRC).to_numpy()
    key = px.sitting_key(tr)
    for k in ("V", "A"):
        const = lang_stats(F3[k], fr)
        ztr = fm.zlang_const(tr[k].to_numpy(float), trfr, const)
        g = pd.DataFrame({"k": key, "z": ztr}).groupby("k").z.agg(["sum", "size"])
        tab = {"z_constants": const, "shrink": 5.0, "n_train_rows": int(len(tr)), "n_sittings": int(len(g)),
               "how": "mean_shrunk[source|date] = sum of z_lang(F3 on train rows) / (n + 5)",
               "mean_shrunk": {i: float(s / (n + 5.0)) for i, s, n in zip(g.index, g["sum"], g["size"])}}
        (PRM / f"sitting_{k}.json").write_text(json.dumps(tab))
    for tag in ("stu_A_skel", "stu_V_full", "stu_A_full"):
        for lg in ("fr", "en"):
            m = np.load(OUT / "models" / f"{tag}_{lg}.npz", allow_pickle=True)
            np.savez_compressed(PRM / f"{tag}_{lg}.npz", coef_folds=m["coef_folds"], mu_folds=m["mu_folds"], idf=m["idf"],
                                kept=m["kept"], ngram=m["ngram"], n_features=m["n_features"])

    # ---- x0 scores on the test rows, computed by the shipped functions
    t = time.time()
    X0 = {nm: np.asarray(getattr(px, fn)(df, PRM), float) for nm, (_, fn) in NEWX.items()}
    print(f"x0 on test rows {time.time() - t:.0f}s", flush=True)
    for nm, f in (("stu2_V", "stu_V_full"), ("stu_A", "stu_A_skel"), ("stu2_A", "stu_A_full")):
        print(f"  {nm}: max |shipped - cross-fitted build| {np.abs(X0[nm] - np.load(OUT / f'{f}.npy')).max():.2e}")
    for nm in ("sit_V", "sit_A"):
        print(f"  {nm}: share of test rows with a train sitting {np.mean(X0[nm] != 0):.4f}")

    # ---- F3 atoms on the raw test rows (what the shipped model computes)
    P3 = json.loads((F3P / "final.json").read_text()); fm._PARAMS_DIR[0] = F3P
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df)); cache = {}
    if any(f["columns"] is None for k in ("V", "A") for f in P3[k]["families"].values()):
        cache["excl_logit"] = fm.excl_logit(df, F3P)
    XA, NA, F3u = {}, {}, {}
    for k in ("V", "A"):
        XA[k], NA[k] = fm.atoms(df, fr, P3, k, ks, cache)
        F3u[k] = XA[k] @ np.array(P3[k]["coef"])
        print(f"{k}: F3 from atoms vs file max err {np.abs(F3u[k] - F3[k]).max():.2e}", flush=True)

    # ---- measured span
    _, VK, AK = fm.load_known_test(); K = {"V": VK, "A": AK}
    spec = json.loads((SUB / "group38_F3_features_final.json").read_text())
    VS = pd.read_parquet(FEAT / "valence_ship/directions.parquet").set_index("id").loc[tm]
    AN = pd.read_parquet(FEAT / "arousal_next/directions.parquet").set_index("id").loc[tm]
    Q, Qparts = {}, {}
    for k in ("V", "A"):
        rec = json.loads((FEAT / f"recipe_{k}.json").read_text()); known = rec["meta"]["known_shapes"]
        known = [s for s in known if s != "LX"]
        D = pd.read_parquet(FEAT / f"directions_{k}.parquet").set_index("id").loc[tm]
        Braw = np.column_stack([K[k][s] - K[k][s].mean() for s in known])
        Bz = np.column_stack([fm.zlang_const(K[k][s], fr, lang_stats(K[k][s], fr)) for s in known])
        B = np.column_stack([Braw, Bz, fr - fr.mean()])
        Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False); Qb = Ub[:, sv > sv[0] * 1e-4]
        cols, names = [Qb], [f"known span (rank {Qb.shape[1]})"]
        for pname, fams in spec["units"][k].items():
            if any(f.startswith("ext:") for f in fams):
                continue
            cols.append(zg(sum(zg(D[f].to_numpy(float)) for f in fams) / np.sqrt(len(fams)))[:, None]); names.append(pname)
        if k == "V":
            cols += [zg(VS.V_L)[:, None], zg(zg(VS.V_S) + zg(VS.V_C))[:, None]]; names += ["S5: V_L", "B1: V_S + V_C (with V_L)"]
        else:
            cols += [zg(AN.A_P2split)[:, None], zg(zg(AN.A_negV) + zg(AN.A_absV))[:, None]]
            names += ["S5: A_P2split", "B1: A_negV + A_absV (with A_P2split)"]
        Q[k], _ = np.linalg.qr(np.column_stack(cols)); Qparts[k] = names
        f3c = F3u[k] - F3u[k].mean()
        print(f"{k}: span rank {Q[k].shape[1]}; F3 outside the span (share of variance) {np.sum((f3c - Q[k] @ (Q[k].T @ f3c)) ** 2) / np.sum(f3c ** 2):.2e}")

    # ---- candidates, residuals, Gram-Schmidt, recipes
    out, recipes, table = {}, {}, []
    for k in ("V", "A"):
        kept_u, kept_x0 = [], []          # unit directions kept so far; (name, z-scored x0 column) of kept candidates
        for nm in ORDER[k]:
            if nm == "V_SC":
                x = (zg(VS.V_S) - zg(VS.V_C)) / np.sqrt(2); ds = None
                xr = x
            else:
                ds = lang_stats(X0[nm], fr); x = fm.zlang_const(X0[nm], fr, ds); xr = X0[nm]
            xc = x - x.mean()
            r = xc - Q[k] @ (Q[k].T @ xc); nov = float(np.sum(r ** 2) / np.sum(xc ** 2))
            for v in kept_u:
                r = r - (v @ r) / (v @ v) * v
            nov_gs = float(np.sum(r ** 2) / np.sum(xc ** 2))
            row = dict(name=nm, target=k, novelty=round(nov, 3), novelty_after_GS=round(nov_gs, 3),
                       corr_F3_FR=round(float(np.corrcoef(xr[fr], F3u[k][fr])[0, 1]), 3),
                       corr_F3_EN=round(float(np.corrcoef(xr[~fr], F3u[k][~fr])[0, 1]), 3))
            if nov_gs < 0.10:
                row["kept"] = False; table.append(row); print("DROP", row); continue
            u = zg(r)
            if ds is not None:
                kept_x0.append((nm, x))
            row.update(kept=True, sd_FR=round(float(u[fr].std()), 3), sd_EN=round(float(u[~fr].std()), 3),
                       kurt=round(float(kurtosis(u, fisher=False)), 2), max_abs=round(float(np.abs(u).max()), 2))
            table.append(row); print(row, flush=True)
            names = list(NA[k]) + [f"x0:{n}" for n, _ in kept_x0]
            X = np.column_stack([XA[k]] + [c for _, c in kept_x0])
            c, *_ = np.linalg.lstsq(X, u, rcond=None)
            err = float(np.abs(X @ c - u).max())          # fit error of the residual in the atoms (round-off)
            u = X @ c                                      # the direction IS its atom form: the shipped model rebuilds it exactly
            kept_u.append(u - u.mean()); out[nm] = u
            cf = {a: float(v) for a, v in zip(names, c) if abs(v) > 1e-10}
            exts = {n: P3[k]["externals"][n] for n in P3[k]["externals"] if f"x0:{n}" in cf}
            exts.update({n: EXT_DEF(NEWX[n][1], lang_stats(X0[n], fr)) for n, _ in kept_x0 if f"x0:{n}" in cf})
            recipes[nm] = dict(name=nm, target=k, vector_parquet="shared/artifacts/push2/directions.parquet", vector_column=nm,
                               u_stats_test=[float(u.mean()), float(u.std())], u_from_atoms=cf, externals=exts, families={},
                               rebuild_max_err=err, novelty_vs_measured=nov, novelty_after_GS=nov_gs,
                               orthogonal_to=Qparts[k] + [n for n in ORDER[k][:ORDER[k].index(nm)] if n in out],
                               stats=row, source="analysis/push2/p05_build.py (x0 in src/push2_ext.py)")
    pd.DataFrame({"id": tm, **out}).to_parquet(OUT / "directions.parquet", index=False)
    for k in ("V", "A"):
        nk = [n for n in out if recipes[n]["target"] == k]
        M = np.corrcoef(np.column_stack([out[n] for n in nk]).T)
        print(f"{k}: mutual max |corr| among kept directions {float(np.abs(M - np.eye(len(nk))).max()):.2e}")
    for k in ("V", "A"):
        mx = max(abs(float(np.corrcoef(out[n], q)[0, 1])) for n in out if recipes[n]["target"] == k for q in Q[k].T)
        print(f"{k}: max |corr| of a new direction with a span basis vector {mx:.2e}")

    # ---- end-to-end rebuild on the raw test rows, then the 10,000-row sample
    CP = OUT / "check_params"
    if CP.exists():
        shutil.rmtree(CP)
    shutil.copytree(F3P, CP); shutil.copytree(PRM, CP / "push2")
    fm._PARAMS_DIR[0] = CP

    def rebuild(frame):
        frr = fm.is_fr(frame); ks_ = fm.known_shapes(frame, frr, fm.t4c_scores(frame)); cache_ = {}
        if any(f["columns"] is None for k in ("V", "A") for f in P3[k]["families"].values()):
            cache_["excl_logit"] = fm.excl_logit(frame, CP)
        res = {}
        for nm, rc in recipes.items():
            k = rc["target"]
            Pk = {"fr_share_test": P3["fr_share_test"],
                  k: dict(families=P3[k]["families"], known_stats=P3[k]["known_stats"], atoms=list(rc["u_from_atoms"]),
                          externals={**P3[k]["externals"], **rc["externals"]})}
            Xk, _ = fm.atoms(frame, frr, Pk, k, ks_, cache_)
            res[nm] = Xk @ np.array(list(rc["u_from_atoms"].values()))
        return res

    t = time.time(); rb = rebuild(df)
    for nm in recipes:
        e = float(np.abs(rb[nm] - out[nm]).max()); recipes[nm]["rebuild_raw_test_max_err"] = e
        print(f"{nm}: rebuild from the raw test CSV max err {e:.2e} (atom-fit round-off of the residual {recipes[nm]['rebuild_max_err']:.2e})")
    print(f"rebuild on all test rows {time.time() - t:.0f}s")
    t = time.time(); smp = fm.read_raw(str(HK / "Dataset files/sample_x_test.csv")); rs = rebuild(smp); ts = time.time() - t
    for nm in recipes:
        recipes[nm]["sample_check"] = dict(rows=len(smp), seconds_all_new_directions=round(ts, 1), nan=int(np.isnan(rs[nm]).sum()),
                                           mean=float(rs[nm].mean()), sd=float(rs[nm].std()))
    print(f"sample {len(smp)} rows, all new directions {ts:.1f}s; NaN {sum(int(np.isnan(v).sum()) for v in rs.values())}")
    json.dump(table, open(OUT / "novelty_table.json", "w"), indent=1)
    for nm, rc in recipes.items():
        (OUT / f"{nm}.json").write_text(json.dumps(rc, indent=1))
    print(f"total {time.time() - t00:.0f}s")


if __name__ == "__main__":
    main()
