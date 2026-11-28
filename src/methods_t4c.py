"""T4c, delta method: keep the organisers' exact NRC means, add only the corrections our recovered lexicon measures;
shrink by the validity of the lexicon for a reader (Kelley, as in T1), not by word-sampling variance.

**Why a delta.** T4a rescores each speech from a recovered word lexicon. That reproduces the organisers' English
means at a held-out r of about 0.92; the rest is mostly multi-word lexicon entries, which a unigram model cannot hold. French
reaches only about 0.37, because the map goes through a machine translation. T4c therefore uses the lexicon only to
measure *differences*:

``x = nrc_X_mean + clip(L(cleaned text, negation, tail weights, sentence length weights) - L(raw text as one doc))``

``L`` is the recovered lexicon mean. The second term is our copy of how the organisers computed ``nrc_X_mean``;
the lexicon's own errors largely cancel in the difference. What remains are our deliberate changes:
- US speaker names and stage directions removed;
- valence negation from the organisers' ctx_* scope features (computed on the English text, so "C'est faux !" =
  "That's not true!" is caught), VADER -0.74 beyond the neutral band, as in T1;
- words outside the neutral band weighted twice;
- sentences weighted by length.

**Why Kelley shrinkage.** The target is a per-text score, most likely a text model reading that exact speech. A
reader of "Très bien !" gives a confident value, not the parliament mean, so word-sampling variance is not noise
relative to the target. As in T1, shrinkage toward the source mean uses ``R(n) = 1 - nu*s2_w/(n*Var_s(n))``.
``nu = 1 - r**2`` comes from the NRC-Warriner word agreement (Mohammad 2018, Table 4). ``Var_s(n)`` is the observed
variance of x at n NRC words (distinct texts, monotone).

**No-NRC-word rows** (the 0.5 fallback): ``x`` = the rescored mean when the lexicon used for rescoring has mass
there (T4b's extended lexicon does), with reliability ``R_fill = (r_NRC,Warriner · r_cv)²``, where ``r_cv`` is the
cross-validated accuracy of the induced word values. Otherwise the source mean. Video placeholders: source mean.
Arousal then gets T1's cue increments.

Run (after methods_t4a.py): ``python src/methods_t4c.py`` (~30 s, peak ~5 GB)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_t1 as t1  # noqa: E402
import methods_t4a as t4a  # noqa: E402
import text_clean as tc  # noqa: E402
from hk_utils import ARTIFACTS, track  # noqa: E402
from methods_t0 import PARAMS_DIR  # noqa: E402

COLS = t1.T1_COLS
MAX_ABS_DELTA = 0.5


def reproduction(texts: pd.Series, langs: pd.Series, lexicons: dict) -> pd.DataFrame:
    """Lexicon mean of the raw text as one document, no negation, no weighting (copy of the organisers' mean)."""
    out = pd.DataFrame({"n_rep": np.zeros(len(texts)), "v_rep": np.nan, "a_rep": np.nan})
    langs = langs.to_numpy()
    for lang, lex in lexicons.items():
        idx = np.flatnonzero(langs == lang)
        if len(idx) == 0 or not lex:
            continue
        words = list(lex)
        h = np.array([lex[w][0] for w in words])
        # same clipped word values as the rescoring (t4a.lexicon_arrays), so the delta compares like with like
        uv = h * np.clip(np.array([lex[w][1] for w in words]) / h, 0, 1)
        ua = h * np.clip(np.array([lex[w][2] for w in words]) / h, 0, 1)
        vec = CountVectorizer(vocabulary=words, token_pattern=t4a.TOKEN_PATTERN, lowercase=True, dtype=np.float64)
        m = vec.transform(texts.iloc[idx].fillna("")).tocsr()
        nh = m @ h
        with np.errstate(divide="ignore", invalid="ignore"):
            out.loc[out.index[idx], "n_rep"] = nh
            out.loc[out.index[idx], "v_rep"] = np.where(nh > 1e-6, (m @ uv) / nh, np.nan)
            out.loc[out.index[idx], "a_rep"] = np.where(nh > 1e-6, (m @ ua) / nh, np.nan)
    return out


def delta_means(df: pd.DataFrame, raw: pd.DataFrame, rep: pd.DataFrame) -> dict:
    """x = nrc mean + clipped (corrected - reproduced) on NRC-hit rows; fill candidates on no-hit rows."""
    n = t1.n_hits(df)
    out = {"n": n}
    # valence negation comes from the organisers' ctx_* scope features, which were computed on the English text the
    # NRC values come from ("C'est faux !" is "That's not true!" there); the word-level delta is then taken without
    # negation, so nothing is counted twice.
    neg = t1.negation_corrected_valence(df) - df["nrc_V_mean"].to_numpy(np.float64)
    for ax, col, rcol, base in (("V", "v_len_noneg", "v_rep", neg), ("A", "a_len", "a_rep", 0.0)):
        d = raw[col].to_numpy() - rep[rcol].to_numpy()
        d = np.where(np.isfinite(d), np.clip(d, -MAX_ABS_DELTA, MAX_ABS_DELTA), 0.0)
        x = np.clip(df[f"nrc_{ax}_mean"].to_numpy(np.float64) + base + d, 0.0, 1.0)
        fill = raw["v_len" if ax == "V" else col].to_numpy()   # rescored mean (word-level negation), n == 0 only
        out[ax] = np.where(n >= 1, x, np.nan)
        out[f"fill_{ax}"] = np.where((n < 1) & np.isfinite(fill), fill, np.nan)
        out[f"delta_{ax}"] = np.where(n >= 1, d, 0.0)
    return out


def fit_kelley(df: pd.DataFrame, x: dict) -> dict:
    """Per source and axis: prior mean, pooled within-speech word variance and the Var(n) table (T1's Kelley)."""
    n = x["n"]
    src = df["source"].to_numpy()
    params = {}
    for s in np.unique(src):
        hit = (src == s) & (n >= 1) & np.isfinite(x["V"])
        two = hit & (n >= 2)
        p = {}
        for ax in ("V", "A"):
            sd = df[f"nrc_{ax}_std"].to_numpy(np.float64)
            s2w = float(np.sum(sd[two] ** 2 * n[two]) / np.sum(n[two] - 1))
            p[ax] = {"mu": float(np.mean(x[ax][hit])), "s2w": s2w, "table": t1.variance_table(x[ax], n, hit),
                     "rows": int(hit.sum())}
        params[s] = p
    return params


def finish(df: pd.DataFrame, x: dict, kp: dict, r_fill: dict | None = None) -> dict:
    """Kelley posterior means (+ optional fill for no-hit rows), cue increments, placeholders get the prior."""
    n = x["n"]
    src = df["source"].to_numpy()
    langs = df["source"].map(tc.LANG).to_numpy()
    out = {"valence": np.empty(len(df)), "arousal": np.empty(len(df)), "rel_v": np.zeros(len(df)),
           "rel_a": np.zeros(len(df)), "filled": np.zeros(len(df))}
    for s, p in kp.items():
        m = src == s
        if not m.any():
            continue
        for ax, name, rel in (("V", "valence", "rel_v"), ("A", "arousal", "rel_a")):
            q = p[ax]
            r = t1.reliability(n[m], q["s2w"], q["table"], t1.NU[ax])
            xx = x[ax][m]
            r = np.where(np.isfinite(xx), r, 0.0)
            post = q["mu"] + r * (np.nan_to_num(xx, nan=q["mu"]) - q["mu"])
            if r_fill is not None:
                f = x[f"fill_{ax}"][m]
                rf = np.array([r_fill.get(lg, {}).get(ax, 0.0) for lg in langs[m]])
                use = np.isfinite(f) & (n[m] < 1)
                post = np.where(use, q["mu"] + rf * (np.nan_to_num(f, nan=q["mu"]) - q["mu"]), post)
                r = np.where(use, rf, r)
                out["filled"][m] = np.maximum(out["filled"][m], use.astype(float))
            out[name][m] = post
            out[rel][m] = r
    ph = tc.is_placeholder(df["clean_text"].fillna(""))
    if ph.any():
        out["valence"][ph] = [kp[s]["V"]["mu"] for s in src[ph]]
        out["arousal"][ph] = [kp[s]["A"]["mu"] for s in src[ph]]
    out["arousal"] = out["arousal"] + t1.cue_increment(df)
    out["delta_v"], out["delta_a"] = x["delta_V"], x["delta_A"]
    out["x_v"], out["x_a"] = x["V"], x["A"]          # unshrunk means (NaN without NRC words), used by f9_sensitivity
    return out


def x_for_rows(df: pd.DataFrame, rescore_lex: dict | None = None) -> dict:
    """Unshrunk delta means for arbitrary rows."""
    langs = df["source"].map(tc.LANG)
    cleaned = tc.clean_for_scoring(df["clean_text"].fillna(""), df["source"], df["year"])
    base = t4a.load_lexicons()
    raw = t4a.rescore(cleaned, langs, rescore_lex or base)
    return delta_means(df, raw, reproduction(df["clean_text"], langs, base))


def score_with(df: pd.DataFrame, params: dict, rescore_lex: dict, base_lex: dict | None = None) -> dict:
    """Score arbitrary rows: rescoring with ``rescore_lex``, reproduction with ``base_lex`` (default: the T4a base
    lexicon in ``$HK_OUT/params``; src/final_model.py passes the notebook's copy)."""
    langs = df["source"].map(tc.LANG)
    cleaned = tc.clean_for_scoring(df["clean_text"].fillna(""), df["source"], df["year"])
    raw = t4a.rescore(cleaned, langs, rescore_lex)
    rep = reproduction(df["clean_text"], langs, base_lex or t4a.load_lexicons())
    return finish(df, delta_means(df, raw, rep), params["kelley"], params.get("r_fill"))


def score(df: pd.DataFrame, params: dict) -> dict:
    """Live-check entry point for T4c (T4a lexicons for both terms)."""
    return score_with(df, params, t4a.load_lexicons())


def fit_and_save():
    """Use ``main``."""
    raise NotImplementedError("run src/methods_t4c.py directly")


def run_delta(method: str, raws: dict, r_fill: dict | None, report: dict) -> dict:
    """Delta means from cached rescoring ``raws[split]``, Kelley fit on distinct train+test (Italy alone), scores."""
    base = t4a.load_lexicons()
    frames, xs = {}, {}
    for split in ("train", "test", "italy"):
        df = t4a.load_with_text(split, COLS)
        raw = raws[split]
        if "id" in raw.columns:
            assert (raw["id"].to_numpy() == df["id"].astype(str).to_numpy()).all()
        rep = reproduction(df["clean_text"], df["source"].map(tc.LANG), base)
        x = delta_means(df, raw, rep)
        ok = (x["n"] >= 1) & np.isfinite(rep["v_rep"].to_numpy())
        report[f"{split}_reproduction_r_V"] = float(np.corrcoef(rep["v_rep"].to_numpy()[ok],
                                                                df["nrc_V_mean"].to_numpy()[ok])[0, 1])
        report[f"{split}_delta_sd"] = [float(np.std(x["delta_V"])), float(np.std(x["delta_A"]))]
        report[f"{split}_fill_rows"] = int(np.isfinite(x["fill_V"]).sum())
        frames[split], xs[split] = df, x
    kp = {}
    for group in (("train", "test"), ("italy",)):
        df = pd.concat([frames[s] for s in group], ignore_index=True)
        x = {k: np.concatenate([xs[s][k] for s in group]) for k in ("V", "A", "n")}
        first = ~df.duplicated(subset=["source", "clean_text"]).to_numpy()
        first &= ~tc.is_placeholder(df["clean_text"].fillna(""))
        kp.update(fit_kelley(df[first].reset_index(drop=True), {k: v[first] for k, v in x.items()}))
    params = {"kelley": kp, "r_fill": r_fill, "MAX_ABS_DELTA": MAX_ABS_DELTA, "NU": t1.NU}
    (PARAMS_DIR / f"{method.lower()}_params.json").write_text(json.dumps(params, indent=1))
    parts = []
    for split in ("train", "test", "italy"):
        df = frames[split]
        out = finish(df, xs[split], kp, r_fill)
        sc = pd.DataFrame({"id": df["id"].astype(str).to_numpy(), "split": split,
                           "source": df["source"].to_numpy(), "year": df["year"].to_numpy()})
        for k, v in out.items():
            sc[k] = np.asarray(v, dtype=np.float32)
        parts.append(sc)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_parquet(ARTIFACTS / f"scores_{method}.parquet", index=False)
    report["scores_nonfinite"] = int((~np.isfinite(scores[["valence", "arousal"]].to_numpy())).sum())
    t = scores[scores["split"] == "test"]
    report["mean_reliability_test"] = {s: [float(g["rel_v"].mean()), float(g["rel_a"].mean())]
                                       for s, g in t.groupby("source")}
    report["filled_test_rows"] = int(t["filled"].sum())
    return params


def main() -> None:
    """T4c: cached T4a rescoring (T4a lexicons), then deltas, Kelley shrinkage and scores_T4c.parquet."""
    report = {"started": time.strftime("%Y-%m-%d %H:%M")}
    with track("T4c total") as st:
        raws = {s: pd.read_parquet(ARTIFACTS / f"t4a_raw_{s}.parquet") for s in ("train", "test", "italy")}
        run_delta("T4c", raws, None, report)
    report.update(runtime_s=round(st["runtime_s"], 1), cpu_s=round(st["cpu_s"], 1),
                  peak_rss_mb=round(st["peak_rss_mb"]), energy_wh_green_algorithms=round(st["energy_wh"], 4))
    (ARTIFACTS / "run_T4c.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))


if __name__ == "__main__":
    main()
