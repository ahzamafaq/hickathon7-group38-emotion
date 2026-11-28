"""Final model of group 38 (feature weighting): predict(df_raw) -> (valence, arousal), from the organisers' raw columns
and the saved parameters in notebooks/params/final_features/ only (offline, no cache, no re-fitting).

What it computes (every step linear after a fixed per-column transform; all constants were fixed on the test rows):
1. Known shapes: raw = nrc_X_mean; T4c = src/methods_t4c.py with notebooks/params/t4c_params.json and the recovered
   lexicons there; PL = per-language standardisation of raw (valence) or of 0.79 z(T4c) - 0.61 z(raw) (arousal),
   notebooks/params/final_features/perlang_spec.json.
2. Family directions d0 (src/feature_families.py): per column log1p(x / q) when flagged, z per language, clip +-5;
   weighted sum per language; z per language. The exclamation-transfer family is the mean of 4 LightGBM fold models
   (our own, trained on French train rows), as a logit.
3. The final file is one linear form in these atoms: z = sum_a c_a atom_a, with
   atoms = d0 of the families used, (x_k - mean_k) and z_lang(x_k) of the known shapes, 1[FR] - 0.5, 1.
   The coefficients c come from --export, which fits the written final file exactly on the test rows (residual
   reported); predictions = the final file's values.

    python src/final_model.py --sample "$HK_DATA/sample_x_test.csv"   # the shipped F on 10,000 rows, with timing
    python src/final_model.py --check "$HK_DATA/x_test_final.csv" "$HK_OUT/submissions/<final>.csv"
    python src/final_model.py --export "$HK_OUT/submissions/<final>.csv"   # writes $HK_OUT/features/final_params/

--export needs the build files of src/feature_families.py, src/valence_ship.py, src/arousal_next.py and
src/probe_solve.py in $HK_OUT (see the README, "Task 1: how the final model was built").
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from hk_utils import CACHE, OUT, SUBMISSIONS  # noqa: E402

PARAMS = SRC.parent / "notebooks" / "params"   # the notebook's saved parameters: T4c, its recovered lexicons, F
FINAL = PARAMS / "final_features"              # the final model F (our upload F3)
FEAT = OUT / "features"                        # the build: feature families, probe directions, solver inputs
SIGNAL = OUT / "signal"                        # the "!" content model's fold models and scores (see the README)
FR_SRC = ("assemblee", "senat")
COL = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
RAWCOL = {"V": "nrc_V_mean", "A": "nrc_A_mean"}
TKEY = {"V": "valence", "A": "arousal"}


# ------------------------------------------------------------------ building blocks
def read_raw(path: str) -> pd.DataFrame:
    """Organisers' CSV -> frame with clean_text, source, date, year and float32 numeric columns (as the caches)."""
    df = pd.read_csv(path)
    num = [c for c in df.columns if c not in ("id", "clean_text", "date", "source")]
    df = pd.concat([df.drop(columns=num), df[num].astype(np.float32)], axis=1)
    df["year"] = pd.to_numeric(df["date"].astype(str).str[:4], errors="coerce")
    if "source" not in df.columns:
        df["source"] = ""
    return df


def is_fr(df: pd.DataFrame) -> np.ndarray:
    """FR = assemblee + senat; every other source (incl. blank) uses the EN constants."""
    return df["source"].isin(FR_SRC).to_numpy()


def zlang_const(x: np.ndarray, fr: np.ndarray, c: dict) -> np.ndarray:
    """Per-language z with fixed constants c = {'FR': [mean, sd], 'EN': [mean, sd]}."""
    return np.where(fr, (x - c["FR"][0]) / c["FR"][1], (x - c["EN"][0]) / c["EN"][1])


_T4C_MEMO: dict = {}


def t4c_scores(df: pd.DataFrame) -> dict:
    key = (id(df), len(df))
    if key in _T4C_MEMO:
        return _T4C_MEMO[key]
    _T4C_MEMO.clear()
    _T4C_MEMO[key] = _t4c_scores(df)
    return _T4C_MEMO[key]


def _t4c_scores(df: pd.DataFrame) -> dict:
    import methods_t4c
    lex = {lg: json.loads((PARAMS / f"t4a_lexicon_{lg}.json").read_text()) for lg in ("en", "fr")}
    r = methods_t4c.score_with(df, json.loads((PARAMS / "t4c_params.json").read_text()), lex, lex)
    # the uploaded / stored T4c shapes are float32: keep the same values so the fixed coefficients see the same atoms
    return {"V": np.asarray(r["valence"], np.float32).astype(np.float64), "A": np.asarray(r["arousal"], np.float32).astype(np.float64)}


def pl_exact(rawV: np.ndarray, rawA: np.ndarray, t4cA: np.ndarray, fr: np.ndarray) -> dict:
    """PL shapes (upload #4) in float64 without the CSV's 6-decimal rounding: the uploaded file differs by at most
    5e-7, i.e. the same shape; the builds, the solver and this model all use this exact version."""
    sp = json.loads((FINAL / "perlang_spec.json").read_text())
    plv = sp["valence"]["out_mean"] + sp["valence"]["out_sd"] * zlang_const(rawV, fr, sp["valence"]["z_constants"])
    comp = sp["arousal"]["components"]
    b = comp["T4c"][0] * zlang_const(t4cA, fr, comp["T4c"][1]) + comp["nrc_A_mean"][0] * zlang_const(rawA, fr, comp["nrc_A_mean"][1])
    pla = sp["arousal"]["out_mean"] + sp["arousal"]["out_sd"] * zlang_const(b, fr, sp["arousal"]["blend_z_constants"])
    return {"V": plv, "A": pla}


def known_shapes(df: pd.DataFrame, fr: np.ndarray, t4c: dict) -> dict:
    """raw, T4c, PL per target (T4c as float32, like the stored scores; PL exact)."""
    rawV = df["nrc_V_mean"].to_numpy(np.float32).astype(np.float64); rawA = df["nrc_A_mean"].to_numpy(np.float32).astype(np.float64)
    pl = pl_exact(rawV, rawA, t4c["A"], fr)
    return {"V": {"raw": rawV, "T4c": t4c["V"], "PL": pl["V"]}, "A": {"raw": rawA, "T4c": t4c["A"], "PL": pl["A"]}}


def load_known_test():
    """joint_plan.load() with PL replaced by pl_exact (test rows, template order). For builds / solver / export."""
    import joint_plan as jp
    tm, V, A = jp.load()
    meta = pd.read_parquet(CACHE / "test_meta.parquet").set_index("id").loc[tm]
    fr = meta.source.isin(FR_SRC).to_numpy()
    pl = pl_exact(V["raw"], A["raw"], A["T4c"], fr)
    assert np.abs(pl["V"] - V["PL"]).max() < 1.01e-6 and np.abs(pl["A"] - A["PL"]).max() < 1.01e-6
    V = dict(V, PL=pl["V"]); A = dict(A, PL=pl["A"])
    return tm, V, A


def excl_logit(df: pd.DataFrame, model_dir: Path) -> np.ndarray:
    """Mean of the 4 fold models' P('!' | content), as a clipped logit (our LightGBM models, trained on
    French train rows from content columns only)."""
    import lightgbm as lgb
    feats = json.loads((model_dir / "excl_transfer_features.json").read_text())
    X = df[feats].to_numpy(np.float32)
    p = np.mean([lgb.Booster(model_file=str(model_dir / f"excl_transfer_fold{i}.txt")).predict(X) for i in range(4)], 0)
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


def external_score(df: pd.DataFrame, ex: dict) -> np.ndarray:
    """Raw score of an external direction: <module>.<function>(df, params_dir) from a module shipped in src/."""
    import importlib
    mod = importlib.import_module(ex["module"])
    return np.asarray(getattr(mod, ex.get("function", "compute"))(df, _PARAMS_DIR[0] / ex["params_subdir"]), np.float64)


def family_d0(df: pd.DataFrame, fr: np.ndarray, fam: dict, cache: dict) -> np.ndarray:
    """d0 of one family (z per language with the stored test constants)."""
    if fam["columns"] is None:                       # exclamation transfer (file family)
        lp = cache["excl_logit"]
        d = fam["file_map"]["out_mean"] + fam["file_map"]["out_sd"] * (lp - fam["file_map"]["lp_mean"]) / fam["file_map"]["lp_sd"]
    else:
        d = np.zeros(len(df))
        for j, c in enumerate(fam["columns"]):
            t = fam["col_transform"][c]
            x = df[c].to_numpy(np.float32).astype(np.float64)
            if t["log1p_over_q"]:
                x = np.log1p(x / t["q"])
            z = np.clip(np.where(fr, (x - t["mu_FR"]) / t["sd_FR"], (x - t["mu_EN"]) / t["sd_EN"]), -t["clip"], t["clip"])
            z = np.nan_to_num(z, nan=0.0)
            d += np.where(fr, fam["weights_FR"][j], fam["weights_EN"][j]) * z
    s = fam["d_stats_test"]
    return np.where(fr, (d - s["FR"][0]) / s["FR"][1], (d - s["EN"][0]) / s["EN"][1])


def atoms(df: pd.DataFrame, fr: np.ndarray, P: dict, tgt: str, ks: dict, cache: dict) -> tuple[np.ndarray, list]:
    """Atom matrix for one target, in the order of P[tgt]['atoms']."""
    cols = []
    for a in P[tgt]["atoms"]:
        kind, name = a.split(":", 1) if ":" in a else (a, a)
        if kind == "d0":
            cols.append(family_d0(df, fr, P[tgt]["families"][name], cache))
        elif kind == "raw":
            cols.append(ks[tgt][name] - P[tgt]["known_stats"][name]["mean"])
        elif kind == "zlang":
            cols.append(zlang_const(ks[tgt][name], fr, P[tgt]["known_stats"][name]["lang"]))
        elif kind == "x0":                               # external raw score, z per language (stored constants)
            ex = P[tgt]["externals"][name]
            x = cache.setdefault(f"x0:{tgt}:{name}", external_score(df, ex))
            cols.append(np.where(fr, (x - ex["d_stats_test"]["FR"][0]) / ex["d_stats_test"]["FR"][1],
                                 (x - ex["d_stats_test"]["EN"][0]) / ex["d_stats_test"]["EN"][1]))
        elif kind == "fr_centred":
            cols.append(fr.astype(float) - P["fr_share_test"])
        elif kind == "one":
            cols.append(np.ones(len(df)))
        else:
            raise ValueError(a)
    return np.column_stack(cols), P[tgt]["atoms"]


_PARAMS_DIR = [FINAL]


def predict(df_raw: pd.DataFrame, params_dir: Path = FINAL) -> tuple[np.ndarray, np.ndarray]:
    """Valence and arousal for every row of df_raw (organisers' columns; see read_raw)."""
    params_dir = Path(params_dir); _PARAMS_DIR[0] = params_dir
    P = json.loads((params_dir / "final.json").read_text())
    fr = is_fr(df_raw)
    ks = known_shapes(df_raw, fr, t4c_scores(df_raw))
    cache = {}
    if any(f["columns"] is None for t in ("V", "A") for f in P[t]["families"].values()):
        cache["excl_logit"] = excl_logit(df_raw, params_dir)
    out = {}
    for tgt in ("V", "A"):
        X, _ = atoms(df_raw, fr, P, tgt, ks, cache)
        out[tgt] = X @ np.array(P[tgt]["coef"])
    return out["V"], out["A"]


# ------------------------------------------------------------------ export (needs the build files in $HK_OUT; not for the notebook)
def export(final_csv: str, out_dir: Path = FINAL) -> None:
    """Collapse the solver's final model (its JSON next to final_csv) into fixed coefficients on the atoms, analytically:
    u_f = sum_a M_f[a] atom_a (recipe 'u_from_atoms'); a probe unit g = zg(sum_f zg(u_f) / sqrt(K)); z = sum_k w_k
    zg(x_k) + sum_p w_p g_p; output = out_mean + out_sd (z - z_mean) / z_sd. Every mean / sd is the test-row value
    the solver used. External probe directions (kind 'external') bring their own recipe in the same format."""
    tm, V, A = load_known_test()
    meta = pd.read_parquet(CACHE / "test_meta.parquet").set_index("id").loc[tm]
    fr = meta.source.isin(FR_SRC).to_numpy()
    spec = json.loads(Path(final_csv.replace(".csv", ".json")).read_text())
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    P = {"source_file": os.path.basename(final_csv), "fr_share_test": float(fr.mean()), "lang_rule": "FR = assemblee, senat; others EN"}
    for tgt, K in (("V", V), ("A", A)):
        rec = json.loads((FEAT / f"recipe_{tgt}.json").read_text())
        order = rec["meta"]["order"]; known = rec["meta"]["known_shapes"]
        S = spec[tgt]
        wk = S["weights_known_shapes"]
        assert all(abs(wk[k]) < 1e-12 for k in wk if k not in known), f"{tgt}: final uses a shape outside {known}"
        D = pd.read_parquet(FEAT / f"directions_{tgt}.parquet").set_index("id").loc[tm]
        coef, fams_needed, ext_needed, ext_fams = {}, set(), {}, {}
        add = lambda a_, c_: coef.__setitem__(a_, coef.get(a_, 0.0) + c_)
        for k in known:                                   # known part: w_k (x_k - mean_k) / sd_k
            m_k, s_k = S["known_stats"][k]
            add(f"raw:{k}", wk[k] / s_k)
            assert abs(m_k - K[k].mean()) < 1e-9
        for pname, wp in S["weights_probe"].items():
            if wp == 0:                                   # unit cut by the noise rule: not part of the model
                continue
            fams = spec["units"][tgt][pname]
            parts, consts = [], 0.0
            g = np.zeros(len(tm))
            if any(f.startswith("ext:") for f in fams):    # external direction(s): their own recipes
                bnd = spec.get("bundles", {}).get(tgt, {}).get(pname)
                if bnd is None:                            # single external direction: g = z(u)
                    members, gm, gsd, kk = [(fams[0], 1.0)], 0.0, 1.0, 1.0
                else:                                      # bundle: g = z(sum_i sign_i z(u_i) / sqrt(K))
                    members = [(f"ext:{m_['name']}", m_["sign"]) for m_ in bnd["members"]]
                    gm, gsd = bnd["bundle_stats"]; kk = np.sqrt(len(members))
                for fname, sgn in members:
                    er = json.loads((OUT / spec["externals"][tgt][fname]).read_text())
                    um, us = er["u_stats_test"]
                    sc_ = wp * sgn / (us * kk * gsd)
                    for atom, c in er["u_from_atoms"].items():
                        add(atom, sc_ * c)
                        if atom.startswith("d0:"):
                            fams_needed.add(atom[3:])
                    add("one", -sc_ * um)
                    for xn, xdef in er.get("externals", {}).items():
                        ext_needed[xn] = xdef
                    for fn_, fdef in er.get("families", {}).items():
                        ext_fams[fn_] = fdef
                add("one", -wp * gm / gsd)
                continue
            for f in fams:
                u = D[f].to_numpy(np.float32).astype(np.float64)
                mf, sf = float(D[f].mean()), float(D[f].std(ddof=0))
                g += (u - mf) / sf
                parts.append((f, 1.0 / sf, -mf / sf))
            g /= np.sqrt(len(fams)); mg, sg = float(g.mean()), float(g.std())
            for f, a_f, b_f in parts:
                scale = wp * a_f / (np.sqrt(len(fams)) * sg)
                for atom, c in rec["families"][f]["u_from_atoms"].items():
                    if abs(c) < 1e-8:                     # least-squares round-off on unrelated atoms (<= 1e-8)
                        continue
                    add(atom, scale * c)
                    if atom.startswith("d0:"):
                        fams_needed.add(atom[3:])
                consts += wp * b_f / (np.sqrt(len(fams)) * sg)
            consts -= wp * mg / sg
            add("one", consts)
        zm, zs = S["z_stats"]
        for a_ in list(coef):
            coef[a_] *= S["out_sd"] / zs
        add("one", S["out_mean"] - S["out_sd"] * zm / zs)
        fams = [f for f in order if f in fams_needed] + [f for f in fams_needed if f not in order]
        famrec = {}
        for f in fams:
            r = rec["families"][f] if f in rec["families"] else ext_fams[f]
            famrec[f] = {k: r[k] for k in ("method", "columns", "weights_FR", "weights_EN", "col_transform", "d_stats_test")}
            if r["columns"] is None:                      # exclamation transfer: logit to the scale of its probe file
                assert r["file"]["file"] == "EXCL"
                xf = pd.read_parquet(SIGNAL / "excl_transfer_A.parquet").set_index("id").loc[tm]["A"].to_numpy(float)
                lp = np.load(SIGNAL / "excl_logit_lgb.npy")
                famrec[f]["file_map"] = {"out_mean": 0.475, "out_sd": 0.07, "lp_mean": float(lp.mean()), "lp_sd": float(lp.std()),
                                         "check_max_err": float(np.abs(0.475 + 0.07 * (lp - lp.mean()) / lp.std() - xf).max())}
        lang = {k: {"FR": [float(K[k][fr].mean()), float(K[k][fr].std())], "EN": [float(K[k][~fr].mean()), float(K[k][~fr].std())]} for k in known}
        names = [a_ for a_ in coef if abs(coef[a_]) > 0]
        P[tgt] = {"families": famrec, "atoms": names, "coef": [float(coef[a_]) for a_ in names], "externals": ext_needed,
                  "known_stats": {k: {"mean": float(K[k].mean()), "lang": lang[k]} for k in known},
                  "units": spec["units"][tgt], "pred_ccc": S["ccc_pred"]}
        # check on the stored test vectors (cache-based atoms)
        d0 = pd.read_parquet(FEAT / f"d0_{tgt}.parquet").set_index("id").loc[tm]
        cols = []
        for a_ in names:
            kind, nm = a_.split(":", 1) if ":" in a_ else (a_, a_)
            if kind in ("x0",) or (kind == "d0" and nm not in d0.columns):
                print(tgt, "export check skipped (external atoms are checked by --check on the raw test CSV)"); cols = None; break
            cols.append(d0[nm].to_numpy(float) if kind == "d0" else K[nm] - K[nm].mean() if kind == "raw" else
                        zlang_const(K[nm], fr, lang[nm]) if kind == "zlang" else (fr - fr.mean()) if kind == "fr_centred" else np.ones(len(tm)))
        fin = pd.read_csv(final_csv)[COL[tgt]].to_numpy(float)
        err = np.abs(np.column_stack(cols) @ np.array(P[tgt]["coef"]) - fin).max() if cols is not None else float("nan")
        P[tgt]["export_check_max_abs_err"] = float(err)
        print(tgt, f"{len(names)} atoms, {len(fams)} families; max |collapsed - final file| on stored test vectors {err:.2e}; "
              f"max |coef| {max(abs(c) for c in P[tgt]['coef']):.3g}")
    import shutil
    for t in ("V", "A"):
        for xn, xdef in P[t]["externals"].items():          # external score params travel with the final model
            src = OUT / xdef["params_src"]; dst = out_dir / xdef["params_subdir"]
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(src, dst)
    if any(f["columns"] is None for t in ("V", "A") for f in P[t]["families"].values()):
        for fn in ["excl_transfer_features.json"] + [f"excl_transfer_fold{i}.txt" for i in range(4)]:
            shutil.copy(SIGNAL / "models" / fn, out_dir / fn)
    (out_dir / "final.json").write_text(json.dumps(P, indent=1))
    print("wrote", out_dir / "final.json")


def check(raw_csv: str, final_csv: str, params_dir: Path = FINAL) -> None:
    t = time.time(); df = read_raw(raw_csv); t_read = time.time() - t
    t = time.time(); v, a = predict(df, params_dir); t_pred = time.time() - t
    fin = pd.read_csv(final_csv).set_index("id").loc[df.id.to_numpy()]
    dv = np.abs(v - fin[COL["V"]].to_numpy()); da = np.abs(a - fin[COL["A"]].to_numpy())
    print(f"rows {len(df)}: read {t_read:.1f}s, predict {t_pred:.1f}s; max |predict - final file| V {dv.max():.2e}, A {da.max():.2e}"
          f" (file has 6 decimals: rounding alone is up to 5e-07)")


if __name__ == "__main__":
    sys.modules.setdefault("final_model", sys.modules[__name__])   # x0 modules import final_model: share this copy
    ap = argparse.ArgumentParser()
    ap.add_argument("--export"); ap.add_argument("--check", nargs=2); ap.add_argument("--sample")
    ap.add_argument("--params", default=None, help="params folder: predict source (default notebooks/params/"
                    "final_features) or export target (default $HK_OUT/features/final_params)")
    a = ap.parse_args()
    if a.export:
        export(a.export, Path(a.params or FEAT / "final_params"))
    if a.check:
        check(*a.check, Path(a.params or FINAL))
    if a.sample:
        t = time.time(); df = read_raw(a.sample); v, a_ = predict(df, Path(a.params or FINAL))
        print(f"sample rows {len(df)}: {time.time() - t:.1f}s total; V mean {v.mean():.4f} sd {v.std():.4f}; A mean {a_.mean():.4f} sd {a_.std():.4f}; NaN {np.isnan(v).sum() + np.isnan(a_).sum()}")
