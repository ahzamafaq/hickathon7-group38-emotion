"""F11 step 1: score every train + test row with our final Task 1 model F4 (+ arousal variants without the "!" channels).

Hi!ckathon #7, group38.  F4 = ``src/final_model.py`` with the parameters in ``notebooks/params/final_features/``
(the notebook's final method F; interim leaderboard CCC 0.60 valence / 0.70 arousal).  F4 = F3 plus the second round of measured directions (push 2:
text students, cue lists, the boilerplate shrink, sitting mood).  Every constant of F4 is fixed, so a row's score does
not depend on the other rows: the raw CSVs are read in chunks.  F4 is defined for the four parliaments of train/test
only; Italy is not scored.

One F4 input looks at other rows: the sitting mood (sit_V, sit_A) is the stored mean of our F3 score over the TRAIN
speeches of the same sitting (source x date).  For a train row that mean includes the row itself.  Its weight in F4 is
tiny (|coef| < 5e-4 on a unit-sd atom), so this does not move the trends; it is noted, not corrected.

Columns written (``$HK_OUT/scores/scores_F4.parquet``):
  id, split, source, F4_V, F4_A      the F4 scores (test rows = our upload, checked below)
  F4_A_nox     F4 arousal without the "!" marks themselves, the rest unchanged (as F3_A_nox in F10):
               (1) the "!" increment inside the T4c shape, which reaches F4 through the raw / per-language T4c atoms,
                   the PL blend and the celled blend;
               (2) the exclamation family atom;
               (3) ctx_before_exclamation_arousal_mean inside the ctx_arousal family;
               new for F4: (4) the three arousal text students (stu_A skeleton, stu2_A full text, A_mask) read "!" as
                   a token; they are recomputed on the text with every "!" removed.
               The exclamation-transfer atom stays (content columns only, as in F10).
  F4_A_strict  F4_A_nox minus the exclamation-transfer atom, the T4c intensifier and audience-cue increments and the
               audience family atom (as F3_A_strict).
  F4_V_noskel  F4 valence without the skeleton direction V_S (as F3_V_noskel).
  F4_V_notext  F4 valence without every text student that reads punctuation tokens: V_S, stu2_V (full text) and V_mask.
The variants are not refitted: the removed atoms are set to zero, the other coefficients are F4's.

Run (about 15-20 min, about 2 GB peak; it reads the raw CSVs in ``$HK_DATA``):
    python analysis/f11_score_f4.py                      # train + test
    python analysis/f11_score_f4.py --upload <F4 file>   # the same, then the test rows against our uploaded F4 file
    python analysis/f11_score_f4.py --limit 20000 --split test   # quick run on the first rows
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

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "analysis"))
import final_model as fm  # noqa: E402
import f10_score_f3 as f10  # noqa: E402  (variant_params, increments, prep: same definitions as F10)

from paths import SCORES  # noqa: E402

PDIR = ROOT / "notebooks" / "params" / "final_features"
RAW = f10.RAW
OUT = Path(SCORES)
CHUNK = 40_000
TEXT_A = ("student_A_skel", "student_A_full", "student_A_mask")     # arousal x0s that read "!" tokens
TEXT_V = ("x0:V_S", "x0:stu2_V", "x0:V_mask")                       # valence text students (punctuation tokens)

# memoised external scores: key (function, tag); the "var" tag reuses the main values except where replaced
_ORIG = fm.external_score
_MEMO: dict = {}
_TAG = ["main"]


def _ext(df: pd.DataFrame, ex: dict) -> np.ndarray:
    key = (ex["module"], ex["function"], _TAG[0])
    if key not in _MEMO:
        _MEMO[key] = _ORIG(df, ex)
    return _MEMO[key]


fm.external_score = _ext


def score_chunk(df: pd.DataFrame, P: dict, PV: dict) -> pd.DataFrame:
    fm._PARAMS_DIR[0] = PDIR
    _MEMO.clear()
    _TAG[0] = "main"
    fr = fm.is_fr(df)
    fm._T4C_MEMO.clear()
    t4c = fm.t4c_scores(df)
    ks = fm.known_shapes(df, fr, t4c)
    lp = fm.excl_logit(df, PDIR)
    res = {"id": df["id"].astype(str).to_numpy(), "source": df["source"].to_numpy()}
    XV, namesV = fm.atoms(df, fr, P, "V", ks, {"excl_logit": lp})
    cV = np.array(P["V"]["coef"])
    res["F4_V"] = XV @ cV
    c1 = cV.copy(); c1[namesV.index("x0:V_S")] = 0.0
    res["F4_V_noskel"] = XV @ c1
    c2 = cV.copy()
    for a in TEXT_V:
        c2[namesV.index(a)] = 0.0
    res["F4_V_notext"] = XV @ c2
    XA, _ = fm.atoms(df, fr, P, "A", ks, {"excl_logit": lp})
    res["F4_A"] = XA @ np.array(P["A"]["coef"])
    # variant pass: the arousal text students on the text without "!", every other x0 reused, celled_A recomputed
    dnx = df.copy()
    dnx["clean_text"] = dnx["clean_text"].fillna("").astype(str).str.replace("!", "", regex=False)
    exA = {e["function"]: e for e in P["A"]["externals"].values()}
    for (mod, fn, tag), v in list(_MEMO.items()):
        if tag == "main" and fn not in TEXT_A and fn != "celled_blend":
            _MEMO[(mod, fn, "var")] = v
    for fn in TEXT_A:
        _MEMO[(exA[fn]["module"], fn, "var")] = _ORIG(dnx, exA[fn])
    inc = f10.increments(df)
    key = next(iter(fm._T4C_MEMO))
    for name, Q in PV.items():
        t4v = {"V": t4c["V"], "A": (t4c["A"] - inc[name]).astype(np.float32).astype(np.float64)}
        fm._T4C_MEMO.clear()
        fm._T4C_MEMO[key] = t4v
        _MEMO.pop(("arousal_next", "celled_blend", "var"), None)   # depends on T4c: recompute per variant
        _TAG[0] = "var"
        ksv = fm.known_shapes(df, fr, t4v)
        Xv, _ = fm.atoms(df, fr, Q, "A", ksv, {"excl_logit": lp})
        res[f"F4_A_{name}"] = Xv @ np.array(Q["A"]["coef"])
    _TAG[0] = "main"
    fm._T4C_MEMO.clear()
    return pd.DataFrame(res)


def run(splits: list[str], limit: int | None) -> pd.DataFrame:
    P = json.loads((PDIR / "final.json").read_text())
    PV = f10.variant_params(P)
    parts = []
    for sp in splits:
        t0, n = time.time(), 0
        for chunk in pd.read_csv(RAW[sp], chunksize=CHUNK, nrows=limit):
            s = score_chunk(f10.prep(chunk), P, PV)
            s.insert(1, "split", sp)
            parts.append(s)
            n += len(s)
            print(f"{sp}: {n:,} rows, {time.time() - t0:.0f}s", flush=True)
    out = pd.concat(parts, ignore_index=True)
    for c in out.columns:
        if c.startswith("F4_"):
            out[c] = out[c].astype(np.float64)
    return out


def check(out: pd.DataFrame, upload: str) -> dict:
    """Test rows must equal our F4 upload (the file has 6 decimals)."""
    t = out[out.split == "test"].set_index("id")
    up = pd.read_csv(upload, dtype={"id": str}).set_index("id").loc[t.index]
    dv = float(np.abs(t["F4_V"].to_numpy() - up["valence_chunks_weighted_mean"].to_numpy()).max())
    da = float(np.abs(t["F4_A"].to_numpy() - up["arousal_chunks_weighted_mean"].to_numpy()).max())
    r = {"test_rows_checked": int(len(t)), "max_abs_diff_V": dv, "max_abs_diff_A": da}
    print("check against the F4 upload:", r, flush=True)
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train,test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--upload", default=None, help="our uploaded F4 file (not in the repository), to check the test rows")
    a = ap.parse_args()
    t0 = time.time()
    out = run(a.split.split(","), a.limit)
    info = {"rows": int(len(out)),
            "by_split_source": {f"{k[0]}|{k[1]}": int(v) for k, v in out.groupby(["split", "source"]).size().items()},
            "nan": {c: int(out[c].isna().sum()) for c in out.columns if c.startswith("F4_")}}
    if "test" in a.split and a.upload:
        info["check"] = check(out, a.upload)
    info["corr_by_source"] = {s: {c: float(np.corrcoef(g["F4_A"], g[c])[0, 1]) for c in ("F4_A_nox", "F4_A_strict")}
                              | {c: float(np.corrcoef(g["F4_V"], g[c])[0, 1]) for c in ("F4_V_noskel", "F4_V_notext")}
                              for s, g in out.groupby("source")}
    info["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(info, indent=1, default=str))
    if a.limit is None and a.split == "train,test":
        OUT.mkdir(parents=True, exist_ok=True)
        out.to_parquet(OUT / "scores_F4.parquet", index=False)
        (OUT / "scores_F4_info.json").write_text(json.dumps(info, indent=1, default=str))
        print("wrote", OUT / "scores_F4.parquet")
