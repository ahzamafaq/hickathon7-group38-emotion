"""T1b: T1 with empirical-Bayes shrinkage driven by a per-row noise variance.

Only ``smyth_prior`` is used by the final pipeline (in T4a); T1b itself was a comparison method.

Same corrections as T1 (soft-band VADER negation, extremes weighting, arousal cue increments). Only the
shrinkage changes:

* **Per-row noise variance** ``se2_i = s2_i / n_i``. ``n_i`` = NRC words in the speech. ``s2_i`` = the speech's own
  within-speech variance of word scores (``nrc_X_std**2 * n/(n-1)``), moderated toward a source-level value by
  Smyth's (2004, limma) empirical-Bayes variance estimator: ``s2_i = (d0*s0^2 + d_i*s2_i)/(d0 + d_i)`` with
  ``d_i = n_i - 1``. ``d0`` and ``s0^2`` are estimated per source from the distribution of log variances. A 1-hit
  speech (std 0, d_i = 0) gets ``s0^2``.
* **Prior** per source: mean ``mu_s`` (precision-weighted) and true-score variance
  ``tau_s^2 = Var(x) - mean(se2)`` (method of moments). Both are fitted on one row per distinct text of
  train + test, speeches with at least one NRC word.
* **Posterior mean** ``mu_s + tau^2/(tau^2 + se2_i) * (x_i - mu_s)``. Speeches without any NRC word (the 0.5
  fallback, flag ``has_nrc = 0``) get ``mu_s``.

Italy is fitted on Italy alone.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import digamma, polygamma

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_t1 as t1  # noqa: E402
from methods_t0 import PARAMS_DIR  # noqa: E402

COLS = t1.T1_COLS


def trigamma(x):
    """Trigamma function ψ'(x)."""
    return polygamma(1, x)


def inv_trigamma(y: float) -> float:
    """Solve trigamma(x) = y for x > 0 by Newton's method (Smyth 2004, appendix)."""
    if y > 1e7:
        return 1.0 / np.sqrt(y)
    if y < 1e-6:
        return 1.0 / y
    x = 0.5 + 1.0 / y
    for _ in range(50):
        tri = trigamma(x)
        dif = tri * (1 - tri / y) / polygamma(2, x)
        x += dif
        if -dif / x < 1e-8:
            break
    return float(x)


def smyth_prior(s2: np.ndarray, d: np.ndarray) -> tuple[float, float]:
    """Empirical-Bayes prior (d0, s0^2) for sample variances ``s2`` with ``d`` degrees of freedom (Smyth 2004)."""
    ok = (d >= 1) & (s2 > 1e-10)
    s2, d = s2[ok], d[ok]
    z = np.log(s2)
    e = z - digamma(d / 2) + np.log(d / 2)
    emean = e.mean()
    evar = np.mean((e - emean) ** 2) * len(e) / (len(e) - 1) - np.mean(trigamma(d / 2))
    if evar > 0:
        d0 = 2 * inv_trigamma(evar)
        s02 = float(np.exp(emean + digamma(d0 / 2) - np.log(d0 / 2)))
    else:
        d0, s02 = np.inf, float(np.exp(emean))
    return float(d0), s02


def row_noise(df: pd.DataFrame, ax: str, d0: float, s02: float) -> np.ndarray:
    """Per-row noise variance of the speech mean: moderated within-speech variance / number of NRC words."""
    n = t1.n_hits(df)
    sd = df[f"nrc_{ax}_std"].to_numpy(np.float64)
    d = np.maximum(n - 1, 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        s2 = np.where(n >= 2, sd ** 2 * n / np.maximum(n - 1, 1), 0.0)
    if np.isinf(d0):
        s2m = np.full_like(s2, s02)
    else:
        s2m = (d0 * s02 + d * s2) / (d0 + d)
    with np.errstate(divide="ignore"):
        return np.where(n >= 1, s2m / np.maximum(n, 1), np.inf)


def fit_t1b(df: pd.DataFrame) -> dict:
    """Fit the Smyth variance prior and the (mu, tau^2) prior per source and axis, on distinct texts."""
    key = ["source", "text_hash"] if "text_hash" in df.columns else ["source"] + COLS
    dd = df.drop_duplicates(subset=key).reset_index(drop=True)
    means = t1.corrected_means(dd)
    n = t1.n_hits(dd)
    src = dd["source"].to_numpy()
    params = {"t1_constants": None, "sources": {}, "distinct_rows": int(len(dd))}
    for s in np.unique(src):
        ms = (src == s) & (n >= 1)
        p = {}
        for key_ in ("V", "A"):
            sd = dd[f"nrc_{key_}_std"].to_numpy(np.float64)
            with np.errstate(divide="ignore", invalid="ignore"):
                s2 = np.where(n >= 2, sd ** 2 * n / np.maximum(n - 1, 1), 0.0)
            d0, s02 = smyth_prior(s2[ms], np.maximum(n[ms] - 1, 0))
            se2 = row_noise(dd.loc[ms], key_, d0, s02)
            x = means[key_][ms]
            tau2 = max(float(np.var(x) - np.mean(se2)), 1e-6)
            for _ in range(20):  # precision-weighted prior mean, then re-estimate tau^2 by moments
                w = 1.0 / (tau2 + se2)
                mu = float(np.sum(w * x) / np.sum(w))
                tau2_new = max(float(np.mean((x - mu) ** 2) - np.mean(se2)), 1e-6)
                if abs(tau2_new - tau2) < 1e-10:
                    break
                tau2 = tau2_new
            rel = tau2 / (tau2 + se2)
            p[key_] = {"d0": d0, "s0_2": s02, "mu": mu, "tau2": tau2, "tau": float(np.sqrt(tau2)),
                       "mean_reliability_distinct": float(rel.mean()), "rows": int(ms.sum())}
        params["sources"][s] = p
    return params


def score(df: pd.DataFrame, params: dict) -> dict:
    """T1b valence / arousal, reliabilities and the has_nrc flag."""
    means = t1.corrected_means(df)
    n = t1.n_hits(df)
    src = df["source"].to_numpy()
    cue = t1.cue_increment(df)
    out = {"valence": np.empty(len(df)), "arousal": np.empty(len(df)), "rel_v": np.empty(len(df)),
           "rel_a": np.empty(len(df)), "has_nrc": (n >= 1).astype(np.float32)}
    for s, p in params["sources"].items():
        m = src == s
        if not m.any():
            continue
        for key_, name, rel in (("V", "valence", "rel_v"), ("A", "arousal", "rel_a")):
            q = p[key_]
            se2 = row_noise(df.loc[m], key_, q["d0"], q["s0_2"])
            r = np.where(np.isfinite(se2), q["tau2"] / (q["tau2"] + np.where(np.isfinite(se2), se2, 1.0)), 0.0)
            out[name][m] = q["mu"] + r * (means[key_][m] - q["mu"])
            out[rel][m] = r
    out["arousal"] = out["arousal"] + cue
    return out


def fit_and_save() -> dict:
    """Fit on train + test (parliaments) and Italy alone; save ``$HK_OUT/params/t1b_params.json``."""
    tt = pd.concat([t1.load_for_fit(s, COLS) for s in ("train", "test")], ignore_index=True)
    params = fit_t1b(tt)
    del tt
    it = fit_t1b(t1.load_for_fit("italy", COLS))
    params["sources"].update(it["sources"])
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    (PARAMS_DIR / "t1b_params.json").write_text(json.dumps(params, indent=1))
    return params
