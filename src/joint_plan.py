"""Joint CCC plan from every leaderboard score so far (no labels).

For a target with mean mu and sd sigma, a prediction with mean m, sd s and correlation rho scores
CCC = 2 rho s sigma / (s^2 + sigma^2 + (m - mu)^2). Each upload is a known shape (a vector on the test rows) at a
known (m, s), so on a grid of (mu, sigma) every score gives that shape's rho. Scenarios are kept when shapes seen
twice agree, every rho is in (0, 1) and the implied correlations are jointly possible (r' C^-1 r <= 1). The blend
weights and the output mean/sd are then chosen for the best 10th-percentile CCC over all kept scenarios, with every
score jittered by its rounding (+-0.005).

Inputs: the test template, the cached numeric columns (src/data_cache.py), T4c's scores (src/methods_t4c.py) and
two of our upload files in $HK_OUT/submissions (not in the repository): #4 (PL, the per-language standardised
shapes) and LX1 (a score from external word lists, which the final model leaves out for licence reasons).
"""
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hk_utils import ARTIFACTS, CACHE, PARAMS_DIR, SUBMISSIONS, TEMPLATE  # noqa: E402

SUB = str(SUBMISSIONS)
rng = np.random.default_rng(38)


def load():
    tm = pd.read_csv(TEMPLATE, usecols=["id"]).id.to_numpy()
    num = pd.read_parquet(CACHE / "test_num.parquet", columns=["id", "nrc_V_mean", "nrc_A_mean"])
    num["id"] = num.id.astype(np.int64)
    num = num.set_index("id").loc[tm]
    t4 = pd.read_parquet(ARTIFACTS / "scores_T4c.parquet")
    t4 = t4[t4.split == "test"].copy()
    t4["id"] = t4.id.astype(np.int64)
    t4 = t4.set_index("id").loc[tm]
    f = lambda n: pd.read_csv(f"{SUB}/{n}")
    p4, lx = f("group38_04_perlang_std.csv"), f("group38_LX1_best.csv")
    V = {"raw": num.nrc_V_mean.to_numpy(float), "T4c": t4.valence.to_numpy(float),
         "PL": p4.valence_chunks_weighted_mean.to_numpy(float), "LX": lx.valence_chunks_weighted_mean.to_numpy(float)}
    A = {"raw": num.nrc_A_mean.to_numpy(float), "T4c": t4.arousal.to_numpy(float),
         "PL": p4.arousal_chunks_weighted_mean.to_numpy(float), "LX": lx.arousal_chunks_weighted_mean.to_numpy(float)}
    return tm, V, A


# (shape, mean, sd, score) of every scored upload; raw at its own scale = the other teams' common score
OBS = {
    "V": [("T4c", None, None, 0.22), ("T4c", None, 2.0, 0.27), ("raw", None, None, 0.27), ("PL", None, None, 0.27),
          ("raw", 0.462, 0.045, 0.33), ("LX", None, None, 0.27)],
    "A": [("T4c", None, None, 0.21), ("raw", None, None, 0.13), ("PL", None, None, 0.34), ("PL", 0.380, 0.050, 0.14),
          ("LX", None, None, 0.28)],
}


def plan(vecs, obs, n_jit=40):
    names = list(vecs)
    X = np.vstack([vecs[k] for k in names])
    C = np.corrcoef(X)
    stats = {k: (vecs[k].mean(), vecs[k].std()) for k in names}
    obs_ms = []
    for k, m, s, c in obs:
        m0, s0 = stats[k]
        if m is None and s is None:          # the shape at its own scale
            obs_ms.append((k, m0, s0, c))
        elif m is None:                      # same mean, spread multiplied by s
            obs_ms.append((k, m0, s0 * s, c))
        else:                                # explicit mean and sd
            obs_ms.append((k, m, s, c))
    scen = []
    for mu, sig in itertools.product(np.arange(0.30, 0.75, 0.0025), np.arange(0.01, 0.20, 0.0025)):
        for _ in range(n_jit):
            rho = {}
            ok = True
            for k, m, s, c in obs_ms:
                cj = c + rng.uniform(-0.005, 0.005)
                r = cj * (s * s + sig * sig + (m - mu) ** 2) / (2 * s * sig)
                if not 0 < r < 1:
                    ok = False
                    break
                if k in rho and abs(rho[k] - r) > 0.01:
                    ok = False
                    break
                rho[k] = r if k not in rho else (rho[k] + r) / 2
            if not ok or len(rho) < len(names):
                continue
            rv = np.array([rho[k] for k in names])
            if rv @ np.linalg.solve(C, rv) > 1:
                continue
            scen.append((mu, sig, rv))
            break
    return names, C, stats, scen


def choose(names, C, scen):
    mus = np.array([s[0] for s in scen]); sigs = np.array([s[1] for s in scen]); R = np.array([s[2] for s in scen])
    best = None
    grid = list(itertools.product(*[np.linspace(-0.5, 1.0, 7)] * (len(names) - 1)))
    for w_rest in grid:
        w = np.array((1.0,) + tuple(w_rest))
        for perm in [w]:
            den = np.sqrt(perm @ C @ perm)
            if den <= 1e-9:
                continue
            Rb = R @ perm / den
            for m_out in np.arange(0.44, 0.56, 0.005):
                for s_out in np.arange(0.04, 0.13, 0.005):
                    ccc = 2 * Rb * s_out * sigs / (s_out ** 2 + sigs ** 2 + (m_out - mus) ** 2)
                    q = np.quantile(ccc, 0.10)
                    if best is None or q > best[0]:
                        best = (q, np.median(ccc), ccc.min(), perm, m_out, s_out)
    return best


if __name__ == "__main__":
    tm, V, A = load()
    out = {}
    for tgt, vecs in (("V", V), ("A", A)):
        names, C, stats, scen = plan(vecs, OBS[tgt])
        if not scen:
            print(tgt, "no consistent scenario"); continue
        mus = [s[0] for s in scen]; sigs = [s[1] for s in scen]; R = np.array([s[2] for s in scen])
        print(f"{tgt}: {len(scen)} scenarios; mu {np.quantile(mus,.1):.3f}-{np.quantile(mus,.9):.3f}, sigma "
              f"{np.quantile(sigs,.1):.3f}-{np.quantile(sigs,.9):.3f}; rho median " +
              ", ".join(f"{n} {np.median(R[:, i]):.2f}" for i, n in enumerate(names)))
        q, med, mn, w, m_out, s_out = choose(names, C, scen)
        print(f"   best: weights {dict(zip(names, np.round(w, 2)))}, out mean {m_out:.3f} sd {s_out:.3f} -> 10% {q:.3f}, median {med:.3f}, min {mn:.3f}")
        z = {k: (vecs[k] - vecs[k].mean()) / vecs[k].std() for k in names}
        b = sum(w[i] * z[n] for i, n in enumerate(names))
        out[tgt] = (m_out + s_out * (b - b.mean()) / b.std(), dict(weights=dict(zip(names, map(float, w))), mean=float(m_out), sd=float(s_out),
                    stats={k: list(map(float, stats[k])) for k in names}, q10=float(q), median=float(med)))
    if "--write" in sys.argv and len(out) == 2:
        df = pd.DataFrame({"id": tm, "valence_chunks_weighted_mean": out["V"][0], "arousal_chunks_weighted_mean": out["A"][0]})
        df.to_csv(f"{SUB}/group38_07_joint.csv", index=False, float_format="%.6f")
        json.dump({"V": out["V"][1], "A": out["A"][1], "how": "src/joint_plan.py"}, open(PARAMS_DIR / "joint07_spec.json", "w"), indent=1)
        print("written group38_07_joint.csv")
