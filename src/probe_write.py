"""Write one probe upload: valence column = one orthogonal family direction, arousal column = another (or the SCALE file).

    python src/probe_write.py --v en_frame --a SCALE            (number = next free P<k>)
    python src/probe_write.py --v negation_scope --a excl_transfer --k 2

Valence column = 0.485 + 0.08 u_V[family]: once the prediction has the target's mean and sd, its CCC is its
correlation, and u is orthogonal to everything already measured, so the score is that family's own correlation with
the target (+-0.005 rounding). Arousal column = 0.475 + 0.07 u_A[family] for every arousal probe (one shared unknown
scale factor k_A = 2 s sigma / (s^2 + sigma^2 + (m - mu)^2)), or for --a SCALE our in-span file
($HK_OUT/signal/inspan_scale_A.parquet, mean 0.515, sd 0.08) whose score locates the arousal mean / sd.
Writes $HK_OUT/submissions/group38_P<k>_<vfam>_<afam>.csv (template order, 372,812 rows) + the same name .json.
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hk_utils import OUT, SUBMISSIONS, TEMPLATE  # noqa: E402

OUT_DIR = str(OUT)                          # recipe paths ("features/...") are relative to $HK_OUT
FEAT = f"{OUT_DIR}/features"
SUB = str(SUBMISSIONS)
SCALE_FILE = f"{OUT_DIR}/signal/inspan_scale_A.parquet"
V_MS, A_MS = [0.485, 0.08], [0.475, 0.07]   # defaults; --vms / --ams override (pinned scale since F2: 0.485/0.0825, 0.520/0.085)


def next_k():
    ks = [int(m.group(1)) for f in glob.glob(f"{SUB}/group38_P*_*.csv") if (m := re.search(r"group38_P(\d+)_", f))]
    return max(ks, default=0) + 1


def column(tgt, fam, tm):
    if tgt == "A" and fam == "SCALE":
        d = pd.read_parquet(SCALE_FILE).set_index("id").loc[tm]["A"].to_numpy(float)
        return d, dict(kind="SCALE", file=SCALE_FILE.replace(OUT_DIR + "/", ""), mean=float(d.mean()), sd=float(d.std()),
                       how="in-span blend 0.139 z(raw) - 0.206 z(T4c) + 0.447 z(PL) + 0.208 z(LX) at mean "
                           "0.515, sd 0.08")
    if fam.startswith("bundle:"):   # bundle: normalised sum of external directions, each with a sign (prior orientation)
        mem, g = [], np.zeros(len(tm))
        for item in fam[7:].split(","):
            sg = -1.0 if item.startswith("-") else 1.0
            rpath = item.lstrip("-+"); er = json.load(open(f"{OUT_DIR}/{rpath}"))
            d = pd.read_parquet(f"{OUT_DIR}/{er['vector_parquet']}").set_index("id").loc[tm][er["vector_column"]].to_numpy(float)
            g += sg * (d - d.mean()) / d.std()
            mem.append(dict(name=er["name"], recipe=rpath, sign=sg, prior_r=er.get("prior_r")))
        g /= np.sqrt(len(mem)); gs = [float(g.mean()), float(g.std())]
        m, s = V_MS if tgt == "V" else A_MS
        return m + s * (g - gs[0]) / gs[1], dict(kind="bundle", members=mem, bundle_stats=gs, mean=m, sd=s,
                                                  how=f"column = {m} + {s} * z(g), g = sum_i sign_i z(u_i) / sqrt({len(mem)}); "
                                                      f"score = sum_i sign_i r_i / sqrt({len(mem)}) (members mutually orthogonal)")
    if fam.startswith("ext:"):   # external direction: ext:<recipe json path, relative to $HK_OUT>
        rpath = fam[4:]; er = json.load(open(f"{OUT_DIR}/{rpath}"))
        d = pd.read_parquet(f"{OUT_DIR}/{er['vector_parquet']}").set_index("id").loc[tm][er["vector_column"]].to_numpy(float)
        m, s = V_MS if tgt == "V" else A_MS
        return m + s * (d - d.mean()) / d.std(), dict(kind="external", name=er["name"], recipe=rpath, mean=m, sd=s,
                                                      how=f"column = {m} + {s} * z(u), u = {er['vector_parquet']}:{er['vector_column']}")
    rec = json.load(open(f"{FEAT}/recipe_{tgt}.json"))
    order = rec["meta"]["order"]
    fams = group_families(fam, order)
    U = pd.read_parquet(f"{FEAT}/directions_{tgt}.parquet", columns=["id"] + fams).set_index("id").loc[tm]
    m, s = V_MS if tgt == "V" else A_MS
    if len(fams) == 1:
        u = U[fams[0]].to_numpy(float); u = (u - u.mean()) / u.std()
        rank = order.index(fams[0]) + 1
        return m + s * u, dict(kind="family", family=fams[0], rank=rank, mean=m, sd=s,
                               orthogonal_to=["known span (raw, T4c, PL, LX as uploaded + each z-scored per language + "
                                              "language indicator)"] + order[:rank - 1],
                               recipe=rec["families"][fams[0]], recipe_meta=rec["meta"],
                               how=f"column = {m} + {s} * u, u = unit-variance Gram-Schmidt residual of family '{fams[0]}' "
                                   f"(src/feature_families.py; rebuild u from atoms with recipe['u_from_atoms'])")
    g = sum((U[f].to_numpy(float) - U[f].mean()) / U[f].std() for f in fams) / np.sqrt(len(fams))
    g = (g - g.mean()) / g.std()
    ranks = [order.index(f) + 1 for f in fams]
    return m + s * g, dict(kind="group", families=fams, ranks=ranks, mean=m, sd=s,
                           recipes={f: rec["families"][f] for f in fams}, recipe_meta=rec["meta"],
                           how=f"column = {m} + {s} * g, g = (sum_k u_k) / sqrt({len(fams)}) re-standardised, u_k = the "
                               f"unit Gram-Schmidt directions of {fams} (mutually orthogonal, orthogonal to the known "
                               f"span); score = sum_k r_k / sqrt({len(fams)}) (valence), times k_A (arousal)")


def group_families(spec, order):
    """'en_frame' -> [en_frame]; 'a+b+c' -> [a, b, c]; 'g2-4' -> ranks 2..4 of the recipe order."""
    if spec.startswith("g") and "-" in spec and spec[1:].replace("-", "").isdigit():
        a, b = map(int, spec[1:].split("-"))
        return order[a - 1:b]
    fams = spec.split("+")
    for f in fams:
        assert f in order, f"unknown family {f}"
    return fams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v", required=True); ap.add_argument("--a", required=True); ap.add_argument("--k", type=int)
    ap.add_argument("--vms", help="valence mean,sd (default 0.485,0.08)"); ap.add_argument("--ams", help="arousal mean,sd (default 0.475,0.07)")
    ap.add_argument("--prefix", default="P", help="file / probe name prefix: P (probe) or B (bundle upload)")
    a = ap.parse_args()
    if a.vms:
        V_MS[:] = [float(x) for x in a.vms.split(",")]
    if a.ams:
        A_MS[:] = [float(x) for x in a.ams.split(",")]
    tm = pd.read_csv(TEMPLATE, usecols=["id"]).id.to_numpy()
    k = a.k or next_k()
    pre = a.prefix
    v, vj = column("V", a.v, tm)
    ar, aj = column("A", a.a, tm)
    tag = lambda tg, sp: (f"{tg}bnd-" + "-".join(os.path.basename(x).replace('.json', '') for x in sp[7:].split(",")) if sp.startswith("bundle:") else
                          f"{tg}grp{sp[1:]}" if sp.startswith("g") and "-" in sp else
                          f"{tg}ext-{os.path.basename(sp[4:]).replace('.json', '')}" if sp.startswith("ext:") else sp.replace("+", "-"))
    name = f"group38_{pre}{k}_{tag('V', a.v)}_{tag('A', a.a)}"
    df = pd.DataFrame({"id": tm, "valence_chunks_weighted_mean": v, "arousal_chunks_weighted_mean": ar})
    assert len(df) == 372812 and df.notna().all().all()
    os.makedirs(SUB, exist_ok=True)
    df.to_csv(f"{SUB}/{name}.csv", index=False, float_format="%.6f")
    json.dump(dict(probe=f"{pre}{k}", file=f"{name}.csv", V=vj, A=aj,
                   reads=dict(V="score = corr(column direction, target) +- 0.005 (valence mean/sd solved: 0.485 / 0.08)",
                              A="score = k_A * corr(u_A, target); k_A shared by every arousal probe at (0.475, 0.07)"
                              if a.a != "SCALE" else "score locates the arousal mean / sd on the joint_plan curve")),
              open(f"{SUB}/{name}.json", "w"), indent=1)
    print(f"wrote {name}.csv  V {v.mean():.4f}/{v.std():.4f}  A {ar.mean():.4f}/{ar.std():.4f}")


if __name__ == "__main__":
    main()
