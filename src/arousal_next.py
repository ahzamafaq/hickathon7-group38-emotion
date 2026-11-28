"""Arousal partner directions for the next paired uploads (one valence direction + one arousal direction per file).

    python src/arousal_next.py          # writes $HK_OUT/features/arousal_next/

Directions (each residualised against the no-LX known span (raw, T4c, PL + their per-language z + language) and every
arousal family direction measured so far (ranks 1-12 = P2, P3, P4), then against the ones listed before it):
  A_L  the current arousal known blend (F2 weights on raw, T4c, PL), standardised inside language x NRC-hit-count
       cells: re-scales speeches whose blend spread comes from having few lexicon words (arousal analog of valence L)
  A_P2split  inside the P2 group: excl_transfer against confront + valence_extremes, (2u1 - u2 - u3) / sqrt(6)
  A_P3split  inside the P3 group: exclam against length + questions + ctx_arousal, (3u_ex - u_len - u_q - u_ctx) / sqrt(12)
  A_negV  minus our valence model (F2 valence, frozen), z per language: negative / attacking speech is more aroused
  A_absV  |z_lang(F2 valence)|: affect magnitude (circumplex U shape), optional
Every one is a recipe in the external-direction format: u = sum coef * atom exactly on the test rows, so
probe_solve.py and final_model.py take them as they take the valence directions of src/valence_ship.py. Non-linear pieces are the
x0 atoms computed by the functions below (offline, from the raw columns + their params folder).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import final_model as fm  # noqa: E402

OUTD = fm.FEAT / "arousal_next"
HIT_EDGES = [0.5, 1.5, 2.5, 4.5, 8.5, 16.5, 32.5]       # NRC hit-count cells: 0, 1, 2, 3-4, 5-8, 9-16, 17-32, 33+


# ------------------------------------------------------------------ x0 score functions (shipped, offline)
def _hits(df: pd.DataFrame) -> np.ndarray:
    return np.rint(np.expm1(df["nrc_hit_count_log"].to_numpy(np.float32).astype(np.float64)))


def celled_from_shapes(raw, t4c, pl, fr, hits, prm) -> np.ndarray:
    b = sum(prm["w"][k] * (x - prm["stats"][k][0]) / prm["stats"][k][1] for k, x in (("raw", raw), ("T4c", t4c), ("PL", pl)))
    cell = np.digitize(hits, prm["edges"]) + (len(prm["edges"]) + 1) * fr.astype(int)
    mu = np.array(prm["cell_mean"])[cell]; sd = np.array(prm["cell_sd"])[cell]
    return (b - mu) / sd


def celled_blend(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    """A_L raw score: arousal known blend standardised inside language x NRC-hit-count cells."""
    prm = json.loads((Path(params_dir) / "celled.json").read_text())
    fr = fm.is_fr(df)
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df))["A"]
    return celled_from_shapes(ks["raw"], ks["T4c"], ks["PL"], fr, _hits(df), prm)


def valence_model(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    """Frozen copy of the F2 valence model (its final.json V part) applied to df."""
    P = json.loads((Path(params_dir) / "final_V.json").read_text())
    fr = fm.is_fr(df)
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df))
    X, _ = fm.atoms(df, fr, P, "V", ks, {})
    return X @ np.array(P["V"]["coef"])


def neg_valence(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return -valence_model(df, params_dir)


def abs_valence(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    prm = json.loads((Path(params_dir) / "absv.json").read_text())
    v = valence_model(df, params_dir); fr = fm.is_fr(df)
    return np.abs(fm.zlang_const(v, fr, prm["lang"]))


# ------------------------------------------------------------------ build
def main():
    FEAT = fm.FEAT
    tm, V, A = fm.load_known_test()
    meta = pd.read_parquet(fm.CACHE / "test_meta.parquet").set_index("id").loc[tm]
    fr = meta.source.isin(fm.FR_SRC).to_numpy()
    num = pd.read_parquet(fm.CACHE / "test_num.parquet", columns=["id", "nrc_hit_count_log"]).set_index("id").loc[tm]
    hits = _hits(num)
    rec = json.loads((FEAT / "recipe_A.json").read_text()); order = rec["meta"]["order"]; known = rec["meta"]["known_shapes"]
    D = pd.read_parquet(FEAT / "directions_A.parquet").set_index("id").loc[tm]
    d0 = pd.read_parquet(FEAT / "d0_A.parquet").set_index("id").loc[tm]
    F2 = json.loads((fm.SUBMISSIONS / "group38_F2_features_final.json").read_text())
    zg = lambda x: (x - x.mean()) / x.std()
    OUTD.mkdir(parents=True, exist_ok=True)
    # known-span basis (as feature_families.build, no LX) + measured family directions (ranks 1-12)
    Braw = np.column_stack([A[k] - A[k].mean() for k in known])
    Bz = np.column_stack([fm.zlang_const(A[k], fr, {"FR": [A[k][fr].mean(), A[k][fr].std()], "EN": [A[k][~fr].mean(), A[k][~fr].std()]}) for k in known])
    B = np.column_stack([Braw, Bz, fr - fr.mean()])
    Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False); Qb = Ub[:, sv > sv[0] * 1e-4]
    measured = order[:12]
    U = np.column_stack([D[f].to_numpy(float) for f in measured])
    Qm, _ = np.linalg.qr(np.column_stack([Qb, U]))
    # atoms available to the recipes
    atom_names = [f"d0:{f}" for f in order] + [f"raw:{k}" for k in known] + [f"zlang:{k}" for k in known] + ["fr_centred", "one"]
    lang = {k: {"FR": [float(A[k][fr].mean()), float(A[k][fr].std())], "EN": [float(A[k][~fr].mean()), float(A[k][~fr].std())]} for k in known}
    atom_cols = [d0[f].to_numpy(float) for f in order] + [A[k] - A[k].mean() for k in known] + \
                [fm.zlang_const(A[k], fr, lang[k]) for k in known] + [fr - fr.mean(), np.ones(len(tm))]
    out, recipes = {}, {}

    x0_done = {}                      # x0 atoms of earlier directions (later ones are residualised against them)

    def finish(name, u, x0_name=None, x0_vec=None, ext=None, prior=""):
        if x0_name:
            ds = {"FR": [float(x0_vec[fr].mean()), float(x0_vec[fr].std())], "EN": [float(x0_vec[~fr].mean()), float(x0_vec[~fr].std())]}
            ext["d_stats_test"] = ds
            x0_done[x0_name] = (fm.zlang_const(x0_vec, fr, ds), ext)
        cols = list(atom_cols) + [v for v, _ in x0_done.values()]
        names = list(atom_names) + [f"x0:{k}" for k in x0_done]
        X = np.column_stack(cols)
        c, *_ = np.linalg.lstsq(X, u, rcond=None)
        err = float(np.abs(X @ c - u).max())
        out[name] = u
        recipes[name] = dict(name=name, target="A", vector_parquet="features/arousal_next/directions.parquet",
                             vector_column=name, u_stats_test=[float(u.mean()), float(u.std())],
                             u_from_atoms={a: float(v) for a, v in zip(names, c) if abs(v) > 1e-10},
                             externals={k: e for k, (_, e) in x0_done.items() if abs(dict(zip(names, c)).get(f"x0:{k}", 0)) > 1e-10},
                             families={}, rebuild_max_err=err, prior=prior)

    def resid(x, extra=()):
        Q = Qm if not extra else np.linalg.qr(np.column_stack([Qm] + list(extra)))[0]
        r = x - Q @ (Q.T @ x)
        return zg(r), float(np.sum(r ** 2) / np.sum((x - x.mean()) ** 2))

    nov = {}
    # A_L: celled known blend
    wk = F2["A"]["weights_known_shapes"]; st = F2["A"]["known_stats"]
    prm = {"w": {k: wk[k] for k in known}, "stats": {k: st[k] for k in known}, "edges": HIT_EDGES}
    b = sum(prm["w"][k] * (A[k] - st[k][0]) / st[k][1] for k in known)
    cell = np.digitize(hits, HIT_EDGES) + (len(HIT_EDGES) + 1) * fr.astype(int)
    ncell = 2 * (len(HIT_EDGES) + 1)
    prm["cell_mean"] = [float(b[cell == c].mean()) if (cell == c).any() else 0.0 for c in range(ncell)]
    prm["cell_sd"] = [float(b[cell == c].std()) if (cell == c).sum() > 1 and b[cell == c].std() > 0 else 1.0 for c in range(ncell)]
    prm["cell_n"] = [int((cell == c).sum()) for c in range(ncell)]
    pdir = OUTD / "params_celled"; pdir.mkdir(exist_ok=True); (pdir / "celled.json").write_text(json.dumps(prm, indent=1))
    xL = celled_from_shapes(A["raw"], A["T4c"], A["PL"], fr, hits, prm)
    xLz = fm.zlang_const(xL, fr, {"FR": [xL[fr].mean(), xL[fr].std()], "EN": [xL[~fr].mean(), xL[~fr].std()]})
    uL, nov["A_L"] = resid(xLz)
    finish("A_L", uL, "celled_A", xL, dict(module="arousal_next", function="celled_blend", params_subdir="celled_A",
                                            params_src="features/arousal_next/params_celled"),
           prior="re-scales the known blend inside language x hit-count cells; the blend's spread now follows lexicon "
                 "coverage (few NRC words = extreme means), the target's spread probably does not. |r| 0.03-0.12, sign open")
    # splits (combinations of measured family directions: orthogonal to P2/P3 units and to everything else)
    u = {f: zg(D[f].to_numpy(float)) for f in measured}
    s2 = zg((2 * u["excl_transfer"] - u["confront"] - u["valence_extremes"]) / np.sqrt(6))
    s3 = zg((3 * u["exclam"] - u["length"] - u["questions"] - u["ctx_arousal"]) / np.sqrt(12))
    for nm, sv_, pr in (("A_P2split", s2, "P2 measured sum r = 0.426 over 3 families; split = (2 r_excl - r_conf - r_vext)/sqrt(6); "
                         "prior: the exclamation transfer carries more (earlier screens): +0.02 to +0.10"),
                        ("A_P3split", s3, "P3 measured sum r = 0.21 over 4; split = (3 r_exclam - rest)/sqrt(12); prior "
                         "+-0.06, sign open (exclam is French-only)")):
        nov[nm] = 1.0
        finish(nm, sv_, prior=pr)
    # A_negV, A_absV: our valence model (frozen F2 V)
    PV = json.loads((fm.FINAL / "final.json").read_text())
    assert PV["source_file"] == "group38_F2_features_final.csv", "export F2 first (final_model.py --export)"
    vdir = OUTD / "params_valence"; vdir.mkdir(exist_ok=True)
    (vdir / "final_V.json").write_text(json.dumps({"V": PV["V"], "fr_share_test": PV["fr_share_test"]}, indent=1))
    # the F2 valence model on the test rows, unrounded (its CSV has 6 decimals): collapsed form on the stored atoms
    d0V = pd.read_parquet(FEAT / "d0_V.parquet").set_index("id").loc[tm]
    cols = []
    for a_ in PV["V"]["atoms"]:
        kind, nm = a_.split(":", 1) if ":" in a_ else (a_, a_)
        cols.append(d0V[nm].to_numpy(float) if kind == "d0" else V[nm] - PV["V"]["known_stats"][nm]["mean"] if kind == "raw" else
                    fm.zlang_const(V[nm], fr, PV["V"]["known_stats"][nm]["lang"]) if kind == "zlang" else
                    (fr - PV["fr_share_test"]) if kind == "fr_centred" else np.ones(len(tm)))
    vF2 = np.column_stack(cols) @ np.array(PV["V"]["coef"])
    vcsv = pd.read_csv(fm.SUBMISSIONS / "group38_F2_features_final.csv")["valence_chunks_weighted_mean"].to_numpy(float)
    assert np.abs(vF2 - vcsv).max() < 1e-6
    xN = -vF2
    xNz = fm.zlang_const(xN, fr, {"FR": [xN[fr].mean(), xN[fr].std()], "EN": [xN[~fr].mean(), xN[~fr].std()]})
    uN, nov["A_negV"] = resid(xNz, extra=[uL])
    finish("A_negV", uN, "negV", xN, dict(module="arousal_next", function="neg_valence", params_subdir="valence_F2",
                                         params_src="features/arousal_next/params_valence"),
           prior="negative / attacking speech is more aroused (confront family, P2, already pointed there); our valence "
                 "model is the best summary of valence. |r| 0.03-0.12, expected sign + (more negative = more aroused)")
    lv = {"FR": [float(vF2[fr].mean()), float(vF2[fr].std())], "EN": [float(vF2[~fr].mean()), float(vF2[~fr].std())]}
    (vdir / "absv.json").write_text(json.dumps({"lang": lv}, indent=1))
    xA = np.abs(fm.zlang_const(vF2, fr, lv))
    xAz = fm.zlang_const(xA, fr, {"FR": [xA[fr].mean(), xA[fr].std()], "EN": [xA[~fr].mean(), xA[~fr].std()]})
    uA, nov["A_absV"] = resid(xAz, extra=[uL, uN])
    finish("A_absV", uA, "absV", xA, dict(module="arousal_next", function="abs_valence", params_subdir="valence_F2",
                                         params_src="features/arousal_next/params_valence"),
           prior="affect magnitude: strongly positive or negative speech is more aroused (circumplex U shape); "
                 "|r| 0.02-0.08, expected sign +")
    pd.DataFrame({"id": tm, **{k: v.astype(np.float64) for k, v in out.items()}}).to_parquet(OUTD / "directions.parquet", index=False)
    for nm, r in recipes.items():
        r["novelty_vs_measured"] = nov[nm]
        (OUTD / f"{nm}.json").write_text(json.dumps(r, indent=1))
    # checks
    allm = np.column_stack([Qm[:, :], np.column_stack(list(out.values()))])
    M = np.corrcoef(np.column_stack(list(out.values())).T)
    print("mutual max |corr| among the new directions:", float(np.abs(M - np.eye(len(out))).max().round(6)))
    S = fm.SUBMISSIONS
    up = {p: pd.read_csv(S / f, usecols=["arousal_chunks_weighted_mean"]).arousal_chunks_weighted_mean.to_numpy(float) for p, f in
          (("P1(SCALE)", "group38_P1_en_frame_SCALE.csv"), ("P2", "group38_P2_Vgrp2-4_Agrp1-3.csv"),
           ("P3", "group38_P3_Vgrp5-8_Agrp4-7_noLX.csv"), ("P4", "group38_P4_Vgrp9-14_Agrp8-12_noLX.csv"),
           ("F2", "group38_F2_features_final.csv"))}
    for nm, x in out.items():
        cm = {p: round(float(np.corrcoef(x, v)[0, 1]), 4) for p, v in up.items()}
        ck = {k: round(float(np.corrcoef(x, A[k])[0, 1]), 4) for k in A}
        print(f"{nm:10s} novelty {nov[nm]:.3f}  corr uploaded A columns {cm}  corr known {ck}  rebuild err {recipes[nm]['rebuild_max_err']:.1e}")


if __name__ == "__main__":
    main()
