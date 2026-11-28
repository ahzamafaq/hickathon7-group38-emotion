"""The four valence directions of the bundle uploads (L, G, S, C), in the external-direction format.

    python src/valence_ship.py        # writes $HK_OUT/features/valence_ship/

Each direction = its raw candidate (x0 function in src/valence_ext.py, or linear in our family directions for G), z per
language, residualised against everything measured that the shipped model can compute: the no-LX known span (raw,
T4c, PL + per-language z + language), the shipped valence units P1, P2 (no-LX rebuilds), P3, P4, then against the
earlier directions in the order L, G, S, C. Their first versions (in $HK_OUT/valence/, see the README) were
residualised against the uploaded P1/P2 columns, which contain LX and cannot ship; the correlation of each shipped
direction with its first version is reported.
"""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
import final_model as fm  # noqa: E402
import valence_ext as vx  # noqa: E402

VAL = fm.OUT / "valence"            # first versions of the directions (skeleton student, cue lists; see the README)
OUTD = fm.FEAT / "valence_ship"
FEAT = fm.FEAT
UNITS_V = {"P1": ["en_frame"], "P2": ["negation_scope", "native_frame", "ctx_valence"],
           "P3": ["questions", "glove_lexV", "length", "nrcD"],
           "P4": ["pronouns", "glove_pc6", "nrcV_spread", "glove_pc4", "emotion_dyn", "glove_pc2"]}
PRIORS = {"V_L": (0.11, [0.0, 0.21]), "V_G": (0.11, [-0.07, 0.22]), "V_S": (0.10, [0.03, 0.18]), "V_C": (0.07, [0.02, 0.14])}


def zg(x):
    x = np.asarray(x, float); return (x - x.mean()) / x.std()


def lang_stats(x, fr):
    return {"FR": [float(x[fr].mean()), float(x[fr].std())], "EN": [float(x[~fr].mean()), float(x[~fr].std())]}


def main():
    tm, V, A = fm.load_known_test()
    meta = pd.read_parquet(fm.CACHE / "test_meta.parquet").set_index("id").loc[tm]
    fr = meta.source.isin(fm.FR_SRC).to_numpy()
    num = pd.read_parquet(fm.CACHE / "test_num.parquet", columns=["id", "nrc_hit_count_log"]).set_index("id").loc[tm]
    hits = vx._hits(num)
    rec = json.loads((FEAT / "recipe_V.json").read_text()); order = rec["meta"]["order"]; known = rec["meta"]["known_shapes"]
    D = pd.read_parquet(FEAT / "directions_V.parquet").set_index("id").loc[tm]
    d0 = pd.read_parquet(FEAT / "d0_V.parquet").set_index("id").loc[tm]
    J = json.loads((VAL / "valence_directions.json").read_text())
    theirs = pd.read_parquet(VAL / "valence_directions.parquet").set_index("id").loc[tm]
    OUTD.mkdir(parents=True, exist_ok=True)
    # ---- params folders (copied into the final model's params at export)
    pv = OUTD / "params_valence_ext"; pv.mkdir(exist_ok=True)
    for lg in ("fr", "en"):
        shutil.copy(VAL / "models" / f"text_skelfreq_Fbc_{lg}.npz", pv / f"text_skelfreq_Fbc_{lg}.npz")
    cm = json.loads((VAL / "_cues_meta.json").read_text())
    (pv / "cues_meta.json").write_text(json.dumps(cm, indent=1, ensure_ascii=False))
    PV = json.loads((fm.FINAL / "final.json").read_text())
    assert PV["source_file"] == "group38_F2_features_final.csv", "export F2 first (final_model.py --export)"
    (pv / "final_V.json").write_text(json.dumps({"V": PV["V"], "fr_share_test": PV["fr_share_test"]}, indent=1))
    # ---- F2 valence model on test (unrounded, collapsed form on the stored atoms)
    cols = []
    for a_ in PV["V"]["atoms"]:
        kind, nm = a_.split(":", 1) if ":" in a_ else (a_, a_)
        cols.append(d0[nm].to_numpy(float) if kind == "d0" else V[nm] - PV["V"]["known_stats"][nm]["mean"] if kind == "raw" else
                    fm.zlang_const(V[nm], fr, PV["V"]["known_stats"][nm]["lang"]) if kind == "zlang" else
                    (fr - PV["fr_share_test"]) if kind == "fr_centred" else np.ones(len(tm)))
    vF2 = np.column_stack(cols) @ np.array(PV["V"]["coef"])
    assert np.abs(vF2 - pd.read_csv(fm.SUBMISSIONS / "group38_F2_features_final.csv").valence_chunks_weighted_mean.to_numpy()).max() < 1e-6
    # ---- raw candidates
    F_lang = lang_stats(vF2, fr); F = fm.zlang_const(vF2, fr, F_lang)
    edges = [e for e in J["directions"]["L_lexicon_by_length"]["hit_bin_edges"] if e != "inf"]
    lab = np.digitize(hits, edges[1:], right=True)
    cells, dev = {}, np.zeros(len(tm))
    for L, m0 in (("FR", fr), ("EN", ~fr)):
        for k in np.unique(lab[m0]):
            m = m0 & (lab == k); cells[f"{L}:{int(k)}"] = [float(F[m].mean()), float(F[m].std()) if F[m].std() > 0 else 1.0, int(m.sum())]
            dev[m] = F[m] - F[m].mean()
    prm = {"edges": edges, "cells": cells, "pooled_sd": float(np.sqrt(np.mean(dev ** 2))), "F_lang": F_lang,
           "cells_fallback": {"FR": [0.0, 1.0], "EN": [0.0, 1.0]}}
    (pv / "lbl.json").write_text(json.dumps(prm, indent=1))
    x0 = {"V_L": vx.cells_transform(F, hits, fr, prm),
          "V_S": np.load(VAL / "_text_skelfreq_Fbc.npy").astype(np.float64),
          "V_C": None}
    cu = pd.read_parquet(VAL / "_cues.parquet").set_index("id").loc[tm]
    x0["V_C"] = cu["z_pos"].to_numpy(np.float32).astype(np.float64) - cu["z_neg"].to_numpy(np.float32).astype(np.float64)
    fns = {"V_L": "lexicon_by_length", "V_S": "skeleton_student", "V_C": "ceremony_conflict"}
    u = {f: zg(D[f].to_numpy(float)) for f in order}
    gG = (3 * u["glove_lexV"] - u["questions"] - u["length"] - u["nrcD"]) / np.sqrt(12)
    # ---- basis: known span + shipped measured units
    Braw = np.column_stack([V[k] - V[k].mean() for k in known])
    Bz = np.column_stack([fm.zlang_const(V[k], fr, lang_stats(V[k], fr)) for k in known])
    B = np.column_stack([Braw, Bz, fr - fr.mean()])
    Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False); Qb = Ub[:, sv > sv[0] * 1e-4]
    units = {p: zg(sum(u[f] for f in fl) / np.sqrt(len(fl))) for p, fl in UNITS_V.items()}
    Q, _ = np.linalg.qr(np.column_stack([Qb] + list(units.values())))
    lang = {k: lang_stats(V[k], fr) for k in known}
    atom_names = [f"d0:{f}" for f in order] + [f"raw:{k}" for k in known] + [f"zlang:{k}" for k in known] + ["fr_centred", "one"]
    atom_cols = [d0[f].to_numpy(float) for f in order] + [V[k] - V[k].mean() for k in known] + \
                [fm.zlang_const(V[k], fr, lang[k]) for k in known] + [fr - fr.mean(), np.ones(len(tm))]
    x0_done, out, recipes, done = {}, {}, {}, []
    tmap = {"V_L": "V1_L_lexicon_by_length", "V_G": "V2_G_P3split_glove_vs_rest", "V_S": "V3_S_skeleton_text_student", "V_C": "V4_C_ceremony_vs_conflict"}
    for nm in ("V_L", "V_G", "V_S", "V_C"):
        if nm == "V_G":
            x = gG
        else:
            ds = lang_stats(x0[nm], fr)
            x = fm.zlang_const(x0[nm], fr, ds)
            x0_done[nm] = (x, dict(module="valence_ext", function=fns[nm], params_subdir="valence_ext",
                                   params_src="features/valence_ship/params_valence_ext", d_stats_test=ds))
        xc = x - x.mean()
        r = xc - Q @ (Q.T @ xc)
        nov = float(np.sum(r ** 2) / np.sum(xc ** 2))
        for v in done:
            r = r - (v @ r) / (v @ v) * v
        nov_gs = float(np.sum(r ** 2) / np.sum(xc ** 2))
        uu = zg(r); done.append(uu); out[nm] = uu
        cols = list(atom_cols) + [v for v, _ in x0_done.values()]
        names = list(atom_names) + [f"x0:{k}" for k in x0_done]
        X = np.column_stack(cols)
        c, *_ = np.linalg.lstsq(X, uu, rcond=None)
        err = float(np.abs(X @ c - uu).max())
        cf = dict(zip(names, c))
        recipes[nm] = dict(name=nm, target="V", vector_parquet="features/valence_ship/directions.parquet",
                           vector_column=nm, u_stats_test=[float(uu.mean()), float(uu.std())],
                           u_from_atoms={a: float(v) for a, v in cf.items() if abs(v) > 1e-10},
                           externals={k: e for k, (_, e) in x0_done.items() if abs(cf.get(f"x0:{k}", 0)) > 1e-10}, families={},
                           rebuild_max_err=err, novelty_vs_measured=nov, novelty_after_GS=nov_gs,
                           prior_r=PRIORS[nm][0], prior_range=PRIORS[nm][1],
                           corr_with_first_version=float(np.corrcoef(uu, theirs[tmap[nm]])[0, 1]),
                           source="src/valence_ship.py (rebuild of the first version in $HK_OUT/valence/)")
    pd.DataFrame({"id": tm, **out}).to_parquet(OUTD / "directions.parquet", index=False)
    for nm, r in recipes.items():
        (OUTD / f"{nm}.json").write_text(json.dumps(r, indent=1))
    S_ = fm.SUBMISSIONS
    up = {p: pd.read_csv(S_ / f, usecols=["valence_chunks_weighted_mean"]).valence_chunks_weighted_mean.to_numpy(float) for p, f in
          (("P1", "group38_P1_en_frame_SCALE.csv"), ("P2", "group38_P2_Vgrp2-4_Agrp1-3.csv"), ("P3", "group38_P3_Vgrp5-8_Agrp4-7_noLX.csv"),
           ("P4", "group38_P4_Vgrp9-14_Agrp8-12_noLX.csv"), ("F2", "group38_F2_features_final.csv"))}
    M = np.corrcoef(np.column_stack(list(out.values())).T)
    print("mutual max |corr|:", float(np.abs(M - np.eye(len(out))).max().round(8)))
    for nm, x in out.items():
        r = recipes[nm]
        print(f"{nm}: novelty {r['novelty_vs_measured']:.3f} (after GS {r['novelty_after_GS']:.3f}); corr with first version "
              f"{r['corr_with_first_version']:.4f}; corr uploaded V columns "
              f"{ {p: round(float(np.corrcoef(x, v)[0, 1]), 4) for p, v in up.items()} }; corr known "
              f"{ {k: round(float(np.corrcoef(x, V[k])[0, 1]), 4) for k in V} }; rebuild err {r['rebuild_max_err']:.1e}")


if __name__ == "__main__":
    main()
