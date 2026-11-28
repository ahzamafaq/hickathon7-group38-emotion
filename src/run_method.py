"""Run one scoring method end to end: fit, score train / test / Italy, write the scores (and optionally a
leaderboard file), validate.

Usage: ``python src/run_method.py T0 [--sub group38_T0.csv]`` (T0 or T1; T4a and T4c have their own scripts)

Outputs (``$HK_OUT``, default ``outputs/``):
* ``scores/scores_<method>.parquet``: id (string; Italy ids are ``it_<n>``), split, source,
  year, valence, arousal (+ any extra variant columns the method returns);
* ``submissions/<sub>`` (test rows only, template order), validated against ``y_test_zero.csv``;
* ``scores/run_<method>.json``: runtime, peak RAM, validation result.
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hk_utils import ARTIFACTS, SUBMISSIONS, track  # noqa: E402
from submission import validate_submission, write_submission  # noqa: E402


def method_registry():
    """Map method name to (fit() -> params, score(df, params) -> dict of arrays, columns needed)."""
    import methods_t0 as t0
    import methods_t1 as t1

    return {"T0": (lambda: t0.fit_and_save_t0(),
                   lambda df, p: dict(zip(("valence", "arousal"), t0.apply_t0(df, p))),
                   t0.T0_COLS),
            "T1": (t1.fit_and_save_t1, t1.score_t1, t1.T1_COLS)}


def run(method: str, sub_name: str | None) -> dict:
    """Fit, score all splits one at a time, write the parquet and (optionally) the validated submission."""
    from methods_t0 import load_split

    fit, score, cols = method_registry()[method]
    report = {"method": method, "started": time.strftime("%Y-%m-%d %H:%M")}
    with track(f"run {method}") as st:
        params = fit()
        parts = []
        test_scores = None
        for split in ("train", "test", "italy"):
            df = load_split(split, cols)
            out = score(df, params)
            sc = pd.DataFrame({"id": df["id"].astype(str).to_numpy(), "split": split,
                               "source": df["source"].to_numpy(), "year": df["year"].to_numpy()})
            for k, v in out.items():
                sc[k] = np.asarray(v, dtype=np.float32)
            if split == "test":
                test_scores = (df["id"].to_numpy(), np.asarray(out["valence"], np.float64),
                               np.asarray(out["arousal"], np.float64))
            parts.append(sc)
            del df
            gc.collect()
        scores = pd.concat(parts, ignore_index=True)
        ARTIFACTS.mkdir(parents=True, exist_ok=True)
        scores.to_parquet(ARTIFACTS / f"scores_{method}.parquet", index=False)
        report["scores_rows"] = {s: int((scores["split"] == s).sum()) for s in ("train", "test", "italy")}
        report["scores_nonfinite"] = int((~np.isfinite(scores[["valence", "arousal"]].to_numpy())).sum())
        if sub_name:
            path = write_submission(*test_scores, SUBMISSIONS / sub_name)
            report["validation"] = validate_submission(path)
    report["runtime_s"] = round(st["runtime_s"], 1)
    report["cpu_s"] = round(st["cpu_s"], 1)
    report["peak_rss_mb"] = round(st["peak_rss_mb"])
    report["energy_wh_green_algorithms"] = round(st["energy_wh"], 4)
    (ARTIFACTS / f"run_{method}.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps(report, indent=1, default=str))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--sub", default=None, help="leaderboard file name, written to $HK_OUT/submissions/")
    a = ap.parse_args()
    run(a.method, a.sub)
