"""T1: a better lexicon score, built only from the provided NRC / ctx / cue columns, with theory-fixed parameters.

No labels exist, so every parameter is either taken from the literature or estimated from the unlabelled data's
own variance structure (empirical Bayes). Steps, per axis X in {V, A}:

1. **Negation (valence only)**: VADER rule (Hutto & Gilbert 2014): a negated word's valence deviation is
   multiplied by ``N_SCALAR = -0.74``. The organisers give, per speech, the share of NRC words inside a 4-token
   post-negation scope (``f_neg``) and their mean valence (``v_neg``), so the speech mean moves by
   ``-1.74 * f_neg * soft(v_neg - 0.5, 0.10)``: only the deviation beyond the neutral band |V-0.5| <= 0.10 is
   flipped (VADER flips sentiment words only). Negation reverses polarity, not activation: arousal is untouched.
2. **Extremes weighting**: words outside the neutral band [0.4, 0.6] count ``1 + GAMMA`` times (GAMMA = 1).
   With the tail share ``p = p_above_060 + p_below_040`` and the share ``g`` of the speech's absolute deviation that
   sits in the tails (band words assumed at |d| = 0.05 on average), the weighted mean deviation is
   ``d * (1 + GAMMA*g) / (1 + GAMMA*p)``. Single-word speeches are unchanged.
3. **Reliability shrinkage (Kelley / empirical Bayes)** toward the source mean ``mu_s``:
   ``x_T1 = mu_s + R * (x - mu_s)``, ``R(n) = 1 - nu * s2_w / (n * Var_s(n))``, clipped to [0, 1], where
   ``n`` = NRC words in the speech, ``s2_w`` = pooled within-speech variance of word scores (from ``nrc_X_std``),
   ``Var_s(n)`` = observed variance of speech means among speeches with ``n`` NRC words (distinct texts, monotone,
   interpolated in log n), and ``nu`` = share of word-level variance that an independent human norm does not
   share: ``1 - r**2`` with the NRC-Warriner word correlations r = 0.814 (V), 0.615 (A) (Mohammad 2018, Table 4).
   No NRC word: R = 0, so the score is the source mean.
4. **Arousal cues (added after shrinkage, they are separate evidence)** in VADER units rescaled from its
   [-4, 4] range to our [0, 1] range (x 1/8): ``+0.0365`` per unit share of exclamation sentences
   (VADER ``!`` increment 0.292), ``+0.0366`` x share of NRC words after an intensifier (VADER booster 0.293),
   ``+0.0365`` if an applause / laughter / interruption cue is present (one emphasis unit).

Variant columns (switches) are returned too, so the effect of each step can be measured: no negation, no extremes weighting,
no shrinkage, neutral (0.5) prior instead of the source mean, no cues.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from methods_t0 import PARAMS_DIR, load_split  # noqa: E402

# --- theory-fixed constants -------------------------------------------------------------------------------
R_NRC_WARRINER = {"V": 0.814, "A": 0.615}          # Mohammad 2018, Table 4 (13,915 common words)
NU = {ax: 1 - r ** 2 for ax, r in R_NRC_WARRINER.items()}  # word-level noise share
VADER_NEG = -0.74                                    # Hutto & Gilbert 2014, N_SCALAR
VADER_UNIT = 1 / 8                                   # VADER valence range [-4, 4] mapped to our [0, 1]
EXCL_INC = 0.292 * VADER_UNIT                        # per exclamation mark
BOOST_INC = 0.293 * VADER_UNIT                       # booster (intensifier) increment
CUE_INC = 0.292 * VADER_UNIT                         # one emphasis unit for an audience-reaction cue
GAMMA = 1.0                                          # tail words weigh 1 + GAMMA
BAND_ABS_DEV = 0.05                                  # mean |d| assumed for words inside the [0.4, 0.6] band
NEUTRAL_HALF_BAND = 0.10                             # |V - 0.5| <= 0.10 = neutral (organisers' ctx_* definition)
N_BINS = [1, 2, 3, 4, 5, 7, 10, 14, 20, 30, 45, 70, 110, 170, 260, 400]

CUE_COLS = ["interruption_cue_present", "native_applause_cue", "native_laughter_cue", "native_interruption_cue"]
T1_COLS = (["nrc_hit_count_log", "ctx_negation_scope_hit_fraction", "ctx_negation_scope_valence_mean",
            "ctx_intensifier_scope_hit_fraction", "native_exclamation_sentence_fraction"] + CUE_COLS
           + [f"nrc_{ax}_{s}" for ax in "VA" for s in ("mean", "std", "mean_abs_neutral", "fraction_above_060",
                                                       "fraction_below_040")])


def n_hits(df: pd.DataFrame) -> np.ndarray:
    """Number of NRC-matched words per speech (inverse of ``nrc_hit_count_log = ln(1 + n)``)."""
    return np.rint(np.expm1(df["nrc_hit_count_log"].to_numpy(np.float64)))


def negation_corrected_valence(df: pd.DataFrame) -> np.ndarray:
    """Speech valence mean after flipping negated words with the VADER scalar (step 1).

    VADER only flips sentiment-bearing words (its lexicon has no neutral words). NRC scores every word, and many
    near-neutral words sit at 0.6-0.7 ("president", "here"), so only the part of the negated words' deviation that
    lies beyond the neutral band |V - 0.5| <= 0.10 is flipped: the band the organisers' own ``ctx_*`` features use
    to call a word non-neutral.
    """
    v = df["nrc_V_mean"].to_numpy(np.float64)
    f = df["ctx_negation_scope_hit_fraction"].to_numpy(np.float64)
    dn = df["ctx_negation_scope_valence_mean"].to_numpy(np.float64) - 0.5
    dn_eff = np.sign(dn) * np.maximum(np.abs(dn) - NEUTRAL_HALF_BAND, 0.0)
    return v + (VADER_NEG - 1.0) * f * dn_eff


def extremes_weighted(x: np.ndarray, df: pd.DataFrame, ax: str, gamma: float = GAMMA) -> np.ndarray:
    """Tail-weighted mean (step 2): words outside [0.4, 0.6] weigh ``1 + gamma``; returns the new speech mean."""
    d = x - 0.5
    m = df[f"nrc_{ax}_mean_abs_neutral"].to_numpy(np.float64)
    p = (df[f"nrc_{ax}_fraction_above_060"].to_numpy(np.float64)
         + df[f"nrc_{ax}_fraction_below_040"].to_numpy(np.float64))
    with np.errstate(divide="ignore", invalid="ignore"):
        g = np.where((p > 0) & (m > 0), (m - BAND_ABS_DEV * (1 - p)) / m, 0.0)
    g = np.clip(np.nan_to_num(g), 0.0, 1.0)
    return 0.5 + d * (1 + gamma * g) / (1 + gamma * p)


def cue_increment(df: pd.DataFrame) -> np.ndarray:
    """Arousal increment from exclamations, intensifiers and audience-reaction cues (step 4)."""
    excl = df["native_exclamation_sentence_fraction"].to_numpy(np.float64)
    boost = df["ctx_intensifier_scope_hit_fraction"].to_numpy(np.float64)
    cue = (df[CUE_COLS].to_numpy(np.float64) > 0).any(axis=1).astype(np.float64)
    return EXCL_INC * excl + BOOST_INC * boost + CUE_INC * cue


def corrected_means(df: pd.DataFrame) -> dict:
    """Steps 1-2 for both axes, plus the variants needed for the switches."""
    v_raw = df["nrc_V_mean"].to_numpy(np.float64)
    a_raw = df["nrc_A_mean"].to_numpy(np.float64)
    v_neg = negation_corrected_valence(df)
    return {
        "V": extremes_weighted(v_neg, df, "V"),         # full
        "V_noneg": extremes_weighted(v_raw, df, "V"),
        "V_noext": v_neg,
        "A": extremes_weighted(a_raw, df, "A"),
        "A_noext": a_raw,
    }


def variance_table(x: np.ndarray, n: np.ndarray, keep: np.ndarray) -> dict:
    """Observed variance of speech means per n-bin (rows in ``keep``), made non-increasing in n."""
    centers, var = [], []
    for lo, hi in zip(N_BINS[:-1], N_BINS[1:]):
        m = keep & (n >= lo) & (n < hi)
        if m.sum() >= 30:
            centers.append(float(np.mean(np.log(n[m]))))
            var.append(float(np.var(x[m], ddof=1)))
    var = np.minimum.accumulate(np.asarray(var))  # isotonic (non-increasing) in n
    return {"log_n": centers, "var": var.tolist()}


def reliability(n: np.ndarray, s2w: float, table: dict, nu: float) -> np.ndarray:
    """Kelley reliability ``R(n) = 1 - nu*s2w/(n*Var(n))`` clipped to [0, 1]; 0 when n = 0."""
    ln = np.log(np.maximum(n, 1))
    var_n = np.exp(np.interp(ln, table["log_n"], np.log(table["var"])))
    with np.errstate(divide="ignore"):
        r = 1 - nu * s2w / (np.maximum(n, 1) * var_n)
    r = np.clip(r, 0.0, 1.0)
    r[n < 1] = 0.0
    return r


def fit_t1(df: pd.DataFrame) -> dict:
    """Estimate per-source shrinkage quantities on unlabelled data (one row per distinct text).

    Distinct texts are used because some procedural texts repeat thousands of times (and all sit in train) and
    would otherwise dominate the variance of short speeches. ``df`` must hold a ``text_hash`` column
    (see ``text_hashes``); without it, distinct feature rows are used instead.
    """
    key = ["source", "text_hash"] if "text_hash" in df.columns else ["source"] + T1_COLS
    dd = df.drop_duplicates(subset=key).reset_index(drop=True)
    means = corrected_means(dd)
    n = n_hits(dd)
    src = dd["source"].to_numpy()
    params = {"constants": {"R_NRC_WARRINER": R_NRC_WARRINER, "NU": NU, "VADER_NEG": VADER_NEG,
                            "EXCL_INC": EXCL_INC, "BOOST_INC": BOOST_INC, "CUE_INC": CUE_INC, "GAMMA": GAMMA,
                            "BAND_ABS_DEV": BAND_ABS_DEV, "NEUTRAL_HALF_BAND": NEUTRAL_HALF_BAND},
              "sources": {}, "distinct_rows": int(len(dd))}
    for s in np.unique(src):
        ms = src == s
        hit = ms & (n >= 1)
        two = ms & (n >= 2)
        p = {"rows_distinct": int(ms.sum())}
        for key in ("V", "V_noneg", "V_noext", "A", "A_noext"):
            ax = key[0]
            sd = dd[f"nrc_{ax}_std"].to_numpy(np.float64)
            s2w = float(np.sum(sd[two] ** 2 * n[two]) / np.sum(n[two] - 1))
            p[key] = {"mu": float(np.mean(means[key][hit])), "s2w": s2w,
                      "table": variance_table(means[key], n, hit)}
        params["sources"][s] = p
    return params


def shrink(x: np.ndarray, n: np.ndarray, src: np.ndarray, params: dict, key: str, prior: str = "source"):
    """Apply reliability shrinkage per source; ``prior`` = 'source' (mu_s) or 'neutral' (0.5)."""
    out = np.empty_like(x)
    rel = np.empty_like(x)
    nu = NU[key[0]]
    for s, p in params["sources"].items():
        m = src == s
        if not m.any():
            continue
        q = p[key]
        r = reliability(n[m], q["s2w"], q["table"], nu)
        mu = q["mu"] if prior == "source" else 0.5
        out[m] = mu + r * (x[m] - mu)
        rel[m] = r
    return out, rel


def score_t1(df: pd.DataFrame, params: dict) -> dict:
    """T1 valence / arousal for every row of ``df`` plus the switch variants and the reliabilities."""
    means = corrected_means(df)
    n = n_hits(df)
    src = df["source"].to_numpy()
    unknown = set(np.unique(src)) - set(params["sources"])
    if unknown:
        raise ValueError(f"no T1 parameters for sources {unknown}")
    cue = cue_increment(df)
    v, rel_v = shrink(means["V"], n, src, params, "V")
    a_shr, rel_a = shrink(means["A"], n, src, params, "A")
    out = {
        "valence": v,
        "arousal": a_shr + cue,
        "v_noneg": shrink(means["V_noneg"], n, src, params, "V_noneg")[0],
        "v_noext": shrink(means["V_noext"], n, src, params, "V_noext")[0],
        "v_noshrink": means["V"],
        "v_neutralprior": shrink(means["V"], n, src, params, "V", prior="neutral")[0],
        "a_noext": shrink(means["A_noext"], n, src, params, "A_noext")[0] + cue,
        "a_nocue": a_shr,
        "a_noshrink": means["A"] + cue,
        "a_neutralprior": shrink(means["A"], n, src, params, "A", prior="neutral")[0] + cue,
        "rel_v": rel_v,
        "rel_a": rel_a,
    }
    # no-NRC-word speeches: the shrunk value is the prior; the no-shrink variants fall back to it too
    nohit = n < 1
    out["v_noshrink"][nohit] = v[nohit]
    out["a_noshrink"][nohit] = a_shr[nohit] + cue[nohit]
    return out


def text_hashes(split: str) -> pd.DataFrame:
    """id + 64-bit hash of ``clean_text`` for one cached split (used to keep one row per distinct text)."""
    import polars as pl

    from hk_utils import CACHE

    t = pl.read_parquet(CACHE / f"{split}_text.parquet").select(
        "id", pl.col("clean_text").hash(seed=38).alias("text_hash"))
    return t.to_pandas()


def load_for_fit(split: str, cols: list[str]) -> pd.DataFrame:
    """``load_split`` + the text hash column."""
    return load_split(split, cols).merge(text_hashes(split), on="id", how="left", validate="one_to_one")


def fit_and_save_t1() -> dict:
    """Fit on train + test pooled (parliaments) and on Italy alone; save the parameters as JSON."""
    tt = pd.concat([load_for_fit(s, T1_COLS) for s in ("train", "test")], ignore_index=True)
    params = fit_t1(tt)
    del tt
    it = fit_t1(load_for_fit("italy", T1_COLS))
    params["sources"].update(it["sources"])
    params["distinct_rows_italy"] = it["distinct_rows"]
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    (PARAMS_DIR / "t1_params.json").write_text(json.dumps(params, indent=1))
    return params
