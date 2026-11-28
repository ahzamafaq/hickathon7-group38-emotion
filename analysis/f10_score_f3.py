"""F10 step 1: score every train + test row with our final Task 1 model F3 (+ two arousal variants without the "!" channels).

Hi!ckathon #7, group38.  F3 = ``src/final_model.py`` with the parameters in ``notebooks/params/final_features/``
(the notebook's final method F; interim leaderboard CCC 0.57 valence / 0.68 arousal).  Every constant of F3 is fixed, so a row's score does not depend
on the other rows: the raw CSVs are read in chunks.  F3 is defined for the four parliaments of train/test only (its
language rule and constants were set on test rows); Italy is not scored.

Columns written (``$HK_OUT/scores/scores_F3.parquet``):
  id, split, source, F3_V, F3_A        the F3 scores (test rows = our upload, checked below)
  F3_A_nox     F3 arousal without the "!" marks themselves, the rest unchanged:
               (1) the "!" increment inside the T4c shape (0.0365 x share of "!" sentences), which reaches F3 through
                   the raw / per-language T4c atoms, the PL blend and the celled blend;
               (2) the exclamation family atom (9 "!" / repeated-punctuation columns);
               (3) ctx_before_exclamation_arousal_mean inside the ctx_arousal family.
               The exclamation-transfer atom stays: it predicts P("!") from content columns only (GloVe means,
               en_* densities, NRC and ctx_* statistics; none of its 140 inputs is a punctuation column).
  F3_A_strict  F3_A_nox minus every other exclamation or cue channel as well: the exclamation-transfer atom, the
               T4c intensifier and audience-cue increments and the audience family atom (the F3 analogue of T1
               ``a_nocue``, plus the content model of "!").
  F3_V_noskel  F3 valence without the skeleton direction V_S (token skeleton incl. punctuation such as "!").
The variants are not refitted: the removed atoms are set to zero, the other coefficients are F3's.

Run (about 5 min, 1.7 GB peak; it reads the 2.8 GB of raw CSV in ``$HK_DATA``):
    python analysis/f10_score_f3.py                      # train + test
    python analysis/f10_score_f3.py --upload <F3 file>   # the same, then the test rows against our uploaded F3 file
    python analysis/f10_score_f3.py --limit 20000 --split test   # quick run on the first rows
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
import final_model as fm  # noqa: E402
import methods_t1 as t1  # noqa: E402
from paths import DATA, SCORES  # noqa: E402

PDIR = ROOT / "notebooks" / "params" / "final_features"
RAW = {"train": Path(DATA) / "x_train_final.csv", "test": Path(DATA) / "x_test_final.csv"}
OUT = Path(SCORES)
CHUNK = 40_000


def variant_params(P: dict) -> dict[str, dict]:
    """F3 arousal parameters with the exclamation (and cue) atoms set to zero."""
    out = {}
    for name, drop_fams in (("nox", ("exclam",)), ("strict", ("exclam", "excl_transfer", "audience"))):
        Q = copy.deepcopy(P)
        A = Q["A"]
        for f in drop_fams:
            j = A["atoms"].index(f"d0:{f}")
            A["coef"][j] = 0.0
        fam = A["families"]["ctx_arousal"]
        k = fam["columns"].index("ctx_before_exclamation_arousal_mean")
        fam["weights_FR"][k] = 0.0
        fam["weights_EN"][k] = 0.0
        out[name] = Q
    return out


def increments(df: pd.DataFrame) -> dict[str, np.ndarray]:
    """The T1 cue points that T4c adds to arousal (methods_t1.cue_increment), split into its parts."""
    excl = t1.EXCL_INC * df["native_exclamation_sentence_fraction"].to_numpy(np.float64)
    boost = t1.BOOST_INC * df["ctx_intensifier_scope_hit_fraction"].to_numpy(np.float64)
    cue = t1.CUE_INC * (df[t1.CUE_COLS].to_numpy(np.float64) > 0).any(axis=1).astype(np.float64)
    return {"nox": excl, "strict": excl + boost + cue}


def score_chunk(df: pd.DataFrame, P: dict, PV: dict) -> pd.DataFrame:
    """F3 V and A exactly as final_model.predict, plus the variants."""
    fm._PARAMS_DIR[0] = PDIR
    fr = fm.is_fr(df)
    fm._T4C_MEMO.clear()
    t4c = fm.t4c_scores(df)                       # memoised on this df: the celled-blend atom reuses it
    ks = fm.known_shapes(df, fr, t4c)
    lp = fm.excl_logit(df, PDIR)
    res = {"id": df["id"].astype(str).to_numpy(), "source": df["source"].to_numpy()}
    cache = {"excl_logit": lp}
    XV, namesV = fm.atoms(df, fr, P, "V", ks, cache)
    cV = np.array(P["V"]["coef"])
    res["F3_V"] = XV @ cV
    cV2 = cV.copy()
    cV2[namesV.index("x0:V_S")] = 0.0
    res["F3_V_noskel"] = XV @ cV2
    XA, _ = fm.atoms(df, fr, P, "A", ks, cache)
    res["F3_A"] = XA @ np.array(P["A"]["coef"])
    inc = increments(df)
    key = next(iter(fm._T4C_MEMO))
    for name, Q in PV.items():
        # T4c arousal without the removed cue points (same float32 storage as the stored T4c shape)
        t4v = {"V": t4c["V"], "A": (t4c["A"] - inc[name]).astype(np.float32).astype(np.float64)}
        fm._T4C_MEMO.clear()
        fm._T4C_MEMO[key] = t4v                  # the celled-blend atom calls fm.t4c_scores(df) again
        ksv = fm.known_shapes(df, fr, t4v)
        Xv, _ = fm.atoms(df, fr, Q, "A", ksv, {"excl_logit": lp})
        res[f"F3_A_{name}"] = Xv @ np.array(Q["A"]["coef"])
    fm._T4C_MEMO.clear()
    return pd.DataFrame(res)


def prep(chunk: pd.DataFrame) -> pd.DataFrame:
    """Same transform as final_model.read_raw, applied to one CSV chunk."""
    num = [c for c in chunk.columns if c not in ("id", "clean_text", "date", "source")]
    df = pd.concat([chunk.drop(columns=num), chunk[num].astype(np.float32)], axis=1).copy()
    df["year"] = pd.to_numeric(df["date"].astype(str).str[:4], errors="coerce")
    if "source" not in df.columns:
        df["source"] = ""
    return df


def run(splits: list[str], limit: int | None) -> pd.DataFrame:
    P = json.loads((PDIR / "final.json").read_text())
    PV = variant_params(P)
    parts = []
    for sp in splits:
        t0, n = time.time(), 0
        for chunk in pd.read_csv(RAW[sp], chunksize=CHUNK, nrows=limit):
            s = score_chunk(prep(chunk), P, PV)
            s.insert(1, "split", sp)
            parts.append(s)
            n += len(s)
            print(f"{sp}: {n:,} rows, {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns:
        if c.startswith("F3_"):
            out[c] = out[c].astype(np.float64)
    return out


def check(out: pd.DataFrame, upload: str) -> dict:
    """Test rows must equal our F3 upload (the file has 6 decimals)."""
    t = out[out.split == "test"].set_index("id")
    up = pd.read_csv(upload, dtype={"id": str}).set_index("id").loc[t.index]
    dv = float(np.abs(t["F3_V"].to_numpy() - up["valence_chunks_weighted_mean"].to_numpy()).max())
    da = float(np.abs(t["F3_A"].to_numpy() - up["arousal_chunks_weighted_mean"].to_numpy()).max())
    r = {"test_rows_checked": int(len(t)), "max_abs_diff_V": dv, "max_abs_diff_A": da}
    print("check against the F3 upload:", r, flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train,test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--upload", default=None, help="our uploaded F3 file (not in the repository), to check the test rows")
    a = ap.parse_args()
    t0 = time.time()
    out = run(a.split.split(","), a.limit)
    info = {"rows": int(len(out)),
            "by_split_source": {f"{k[0]}|{k[1]}": int(v) for k, v in out.groupby(["split", "source"]).size().items()},
            "nan": {c: int(out[c].isna().sum()) for c in out.columns if c.startswith("F3_")}}
    if "test" in a.split and a.upload:
        info["check"] = check(out, a.upload)
    info["corr_by_source"] = {s: {c: float(np.corrcoef(g["F3_A"], g[c])[0, 1]) for c in ("F3_A_nox", "F3_A_strict")}
                              | {"F3_V_noskel": float(np.corrcoef(g["F3_V"], g["F3_V_noskel"])[0, 1])}
                              for s, g in out.groupby("source")}
    info["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(info, indent=1, default=str))
    if a.limit is None and a.split == "train,test":
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT / "scores_F3.parquet", index=False)
        (OUT / "scores_F3_info.json").write_text(json.dumps(info, indent=1, default=str))
        print("wrote", OUT / "scores_F3.parquet")
