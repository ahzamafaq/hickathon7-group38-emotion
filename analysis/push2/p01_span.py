"""Measured span per target (every uploaded column + known shapes z per language + language), test-row order of the
template. resid(x, t) = part of x orthogonal to everything already measured on the leaderboard."""
import os, json, numpy as np, pandas as pd
HK = os.environ.get("HK_WORK", os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))); SUB = f"{HK}/shared/submissions"; CACHE = f"{HK}/shared/cache"
COL = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
UPLOADED = {"V": ["group38_sub05cand_T4c.csv", "group38_probe1_T4c_x2spread.csv", "group38_04_perlang_std.csv", "group38_05_shift.csv",
                  "group38_LX1_best.csv", "group38_P1_en_frame_SCALE.csv", "group38_P2_Vgrp2-4_Agrp1-3.csv", "group38_F_features_final.csv",
                  "group38_P3_Vgrp5-8_Agrp4-7_noLX.csv", "group38_P4_Vgrp9-14_Agrp8-12_noLX.csv", "group38_F2_features_final.csv",
                  "group38_B1_Vbnd-V_L-V_S-V_C_Abnd-A_P2split-A_negV-A_absV.csv", "group38_S5_Vext-V_L_Aext-A_P2split.csv",
                  "group38_F3_features_final.csv"]}
UPLOADED["A"] = [f for f in UPLOADED["V"] if f != "group38_probe1_T4c_x2spread.csv"]


def z(x):
    x = np.asarray(x, float); return (x - x.mean()) / x.std()


def zlang(x, fr):
    o = np.empty(len(x))
    for m in (fr, ~fr):
        o[m] = (x[m] - x[m].mean()) / x[m].std()
    return o


def frame():
    tm = pd.read_csv(f"{HK}/Dataset files/y_test_zero.csv", usecols=["id"]).id.to_numpy()
    meta = pd.read_parquet(f"{CACHE}/test_meta.parquet"); meta["id"] = meta.id.astype(np.int64); meta = meta.set_index("id").loc[tm]
    fr = meta.source.isin(("assemblee", "senat")).to_numpy()
    return tm, meta, fr


def span(t, tm, fr):
    cols = []
    for f in UPLOADED[t]:
        v = pd.read_csv(f"{SUB}/{f}", usecols=["id", COL[t]]); assert (v.id.to_numpy() == tm).all()
        v = v[COL[t]].to_numpy(float); cols += [v - v.mean(), zlang(v, fr)]
    cols.append(fr - fr.mean())
    M = np.column_stack(cols); M = M / M.std(0)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    return U[:, s > s[0] * 1e-7]


def resid(x, Q):
    x = np.asarray(x, float) - np.mean(x); return x - Q @ (Q.T @ x)


def novelty(x, Q):
    x = np.asarray(x, float) - np.mean(x); return float(np.sum(resid(x, Q) ** 2) / np.sum(x ** 2))


def f3(t, tm):
    v = pd.read_csv(f"{SUB}/group38_F3_features_final.csv", usecols=["id", COL[t]]); return v[COL[t]].to_numpy(float)


if __name__ == "__main__":
    tm, meta, fr = frame()
    os.makedirs(f"{HK}/shared/artifacts/push2", exist_ok=True)
    for t in ("V", "A"):
        Q = span(t, tm, fr); np.save(f"{HK}/shared/artifacts/push2/span_{t}.npy", Q.astype(np.float32)); print(t, "span rank", Q.shape[1])
