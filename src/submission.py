"""Write and validate leaderboard files in the exact format of ``y_test_zero.csv``.

The template has 372,812 rows and the columns ``id, valence_chunks_weighted_mean, arousal_chunks_weighted_mean``;
its ids are in the order of ``x_test_final.csv``. ``validate_submission`` re-reads a written file and checks it
against the template independently of the code that wrote it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hk_utils import TARGET_COLS, TEMPLATE  # noqa: E402


def write_submission(ids, valence, arousal, path: Path) -> Path:
    """Write predictions in template order. ``ids`` must cover every template id exactly once."""
    tmpl = pd.read_csv(TEMPLATE, usecols=["id"])
    pred = pd.DataFrame({"id": np.asarray(ids).astype(np.int64),
                         TARGET_COLS[0]: np.asarray(valence, dtype=np.float64),
                         TARGET_COLS[1]: np.asarray(arousal, dtype=np.float64)})
    if pred["id"].duplicated().any():
        raise ValueError("duplicate ids in predictions")
    out = tmpl.merge(pred, on="id", how="left", validate="one_to_one")
    if out[TARGET_COLS].isna().any().any():
        raise ValueError(f"{int(out[TARGET_COLS].isna().any(axis=1).sum())} template ids have no prediction")
    path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(path, index=False, float_format="%.6f")
    return path


def validate_submission(path: Path) -> dict:
    """Check a submission file against the template; raise AssertionError on any failure.

    Checks: exact column names and order; same row count; identical ids in identical order; float-parsable
    values; no NaN / inf; not constant (each target has more than one distinct value).
    Returns a dict of the checks and simple statistics.
    """
    tmpl = pd.read_csv(TEMPLATE)
    sub = pd.read_csv(path)
    res = {"file": str(path), "rows": len(sub), "template_rows": len(tmpl)}
    assert list(sub.columns) == list(tmpl.columns), f"columns {list(sub.columns)} != {list(tmpl.columns)}"
    res["columns_ok"] = True
    assert len(sub) == len(tmpl), f"row count {len(sub)} != {len(tmpl)}"
    res["row_count_ok"] = True
    assert sub["id"].dtype.kind == "i", f"id dtype {sub['id'].dtype}"
    assert (sub["id"].to_numpy() == tmpl["id"].to_numpy()).all(), "ids differ from template (set or order)"
    assert set(sub["id"]) == set(tmpl["id"]) and not sub["id"].duplicated().any()
    res["ids_same_set_and_order"] = True
    for c in TARGET_COLS:
        assert sub[c].dtype.kind == "f", f"{c} dtype {sub[c].dtype} is not float"
        v = sub[c].to_numpy()
        assert np.isfinite(v).all(), f"{c} has NaN/inf"
        assert np.unique(v).size > 1, f"{c} is constant"
        res[c] = {"min": float(v.min()), "mean": float(v.mean()), "sd": float(v.std()), "max": float(v.max()),
                  "n_distinct": int(np.unique(v).size)}
    res["finite_float_nonconstant"] = True
    return res


def submission_from_scores(method: str, file_name: str) -> dict:
    """Write ``$HK_OUT/submissions/<file_name>`` from the test rows of ``scores_<method>.parquet`` and validate."""
    from hk_utils import ARTIFACTS, SUBMISSIONS

    sc = pd.read_parquet(ARTIFACTS / f"scores_{method}.parquet")
    sc = sc[sc["split"] == "test"]
    path = write_submission(sc["id"].astype(np.int64), sc["valence"], sc["arousal"], SUBMISSIONS / file_name)
    return validate_submission(path)


if __name__ == "__main__":
    import json

    if len(sys.argv) == 4 and sys.argv[1] == "--from-scores":
        print(json.dumps(submission_from_scores(sys.argv[2], sys.argv[3]), indent=1))
    else:
        for p in sys.argv[1:]:
            print(json.dumps(validate_submission(Path(p)), indent=1))
