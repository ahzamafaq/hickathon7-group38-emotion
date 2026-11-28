"""T0 baseline: valence = ``nrc_V_mean``, arousal = ``nrc_A_mean``.

The only "missing" values in the data are speeches with no NRC word (``nrc_hit_count_log == 0``), where the
organisers' pipeline put the fallback 0.5. T0 replaces those with the per-source median of the speeches that do
have NRC words. The medians are fitted on train + test pooled (both unlabelled) for the four parliaments and on
Italy alone for Italy, and saved to ``$HK_OUT/params/t0_params.json`` (the notebook ships its own copy in
``notebooks/params/``).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hk_utils import CACHE, PARAMS_DIR  # noqa: E402

T0_COLS = ["nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean"]


def load_split(split: str, cols: list[str]) -> pd.DataFrame:
    """Return id, source, year and the requested numeric columns of one cached split (float32 kept)."""
    meta = pq.read_table(CACHE / f"{split}_meta.parquet", columns=["id", "source", "year"]).to_pandas()
    num = pq.read_table(CACHE / f"{split}_num.parquet", columns=["id"] + cols).to_pandas()
    df = meta.merge(num, on="id", how="left", validate="one_to_one")
    df.insert(1, "split", split)
    return df


def fit_t0(df: pd.DataFrame) -> dict:
    """Per-source medians of ``nrc_V_mean`` / ``nrc_A_mean`` over speeches with at least one NRC word."""
    hit = df[df["nrc_hit_count_log"] > 0]
    med = hit.groupby("source")[["nrc_V_mean", "nrc_A_mean"]].median()
    return {src: {"V": float(r["nrc_V_mean"]), "A": float(r["nrc_A_mean"])} for src, r in med.iterrows()}


def apply_t0(df: pd.DataFrame, params: dict) -> tuple[np.ndarray, np.ndarray]:
    """T0 scores: NRC means, with no-hit speeches set to their source's median."""
    v = df["nrc_V_mean"].to_numpy(np.float64).copy()
    a = df["nrc_A_mean"].to_numpy(np.float64).copy()
    miss = (df["nrc_hit_count_log"].to_numpy() <= 0)
    src = df["source"].to_numpy()
    for s, p in params.items():
        m = miss & (src == s)
        v[m], a[m] = p["V"], p["A"]
    return v, a


def fit_and_save_t0() -> dict:
    """Fit T0 medians on train+test (parliaments) and Italy (alone); save them as JSON."""
    tt = pd.concat([load_split(s, T0_COLS) for s in ("train", "test")], ignore_index=True)
    params = fit_t0(tt)
    params.update(fit_t0(load_split("italy", T0_COLS)))
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    (PARAMS_DIR / "t0_params.json").write_text(json.dumps(params, indent=1))
    return params
