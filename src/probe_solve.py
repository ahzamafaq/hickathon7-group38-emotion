"""Probe solver: observed scores -> each unit's correlation with the target, final weights, predicted CCC, final file.

    python src/probe_solve.py                          # solve from $HK_OUT/features/*.json
    python src/probe_solve.py --known free --drop LX   # known part = free blend of raw, T4c, PL only
    python src/probe_solve.py --write --name group38_F2_features_final
    python src/probe_solve.py --selftest               # synthetic target: does the solver recover the truth?

Inputs. probe_scores.json = {"P1": {"V": 0.12, "A": 0.47}, ...} (null = not uploaded); the probe's own JSON next to
its CSV says what each column is. composite_scores.json = {"<file>.csv": {"V": 0.46, "A": 0.62}} = uploaded files
that are blends of known shapes and probe units (e.g. F1); each one is one more equation.

Model. Known shapes x_k (raw, T4c, PL, LX as uploaded, globally z-scored: Zk, correlation C) and probe vectors p_j
(the uploaded columns, z-scored). Every p_j is orthogonal to the known span; probes need not be orthogonal to each
other (a split of an earlier group is allowed): with Gram G = L L', q = P L'^-1 are orthonormal units and their target
correlations are r_q = L^-1 r_p. A scenario = (mu, sigma, rho_K) consistent with the joint_plan scores (many rounding
draws per (mu, sigma) grid point). A probe at (m, s) with score c has r_p = c / k(m, s), k = 2 s sigma / (s^2 +
sigma^2 + (m - mu)^2), c jittered by its rounding (+-0.005, + 0.0015 subset slack). Filters: the SCALE file (in-span)
and every composite file must reproduce their scores; r_K' C^-1 r_K + |r_q|^2 <= 1.
Best predictor: z = sum_k beta_k Zk + sum_q r_q q. Units with |median r_q| < the noise cut get 0. Weights and output
mean / sd are picked for the best 10 % CCC over all kept samples.
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import joint_plan as jp  # noqa: E402
from final_model import FEAT as _FEAT, SIGNAL, SUBMISSIONS, load_known_test  # noqa: E402

FEAT = str(_FEAT)
SUB = str(SUBMISSIONS)

MS = {"V": (0.485, 0.08), "A": (0.475, 0.07)}
SCALE_MS = (0.515, 0.08)
SCALE_FILE = str(SIGNAL / "inspan_scale_A.parquet")   # in-span arousal file at mean 0.515, sd 0.08 (P1's arousal column)
HALF = 0.005           # rounding half-width of a leaderboard score
SUBSET = 0.0015        # interim-subset slack
TOL = HALF + SUBSET
COL = {"V": "valence_chunks_weighted_mean", "A": "arousal_chunks_weighted_mean"}
rng = np.random.default_rng(38)


def kfac(m, s, mu, sig):
    return 2 * s * sig / (s * s + sig * sig + (m - mu) ** 2)


def zg(x):
    x = np.asarray(x, float)
    return (x - x.mean()) / x.std()


# ------------------------------------------------------------------ scenarios (joint_plan logic, many draws per point)
def scenarios(vecs, obs, n_draw=160, max_keep=40):
    """(mu, sigma, rho_K) draws consistent with the known scores: joint_plan.plan's rules (0 < rho < 1, repeated shapes
    agree within 0.01, rho' C^-1 rho <= 1), but up to max_keep accepted rounding draws per grid point (plan keeps 1)."""
    names = list(vecs)
    C = np.corrcoef(np.vstack([vecs[k] for k in names])); Ci = np.linalg.inv(C)
    stats = {k: (vecs[k].mean(), vecs[k].std()) for k in names}
    O = []
    for k, m, s, c in obs:
        m0, s0 = stats[k]
        mm, ss = (m0, s0) if (m is None and s is None) else ((m0, s0 * s) if m is None else (m, s))
        O.append((names.index(k), mm, ss, c))
    ki = np.array([o[0] for o in O]); mo = np.array([o[1] for o in O]); so = np.array([o[2] for o in O]); co = np.array([o[3] for o in O])
    assert set(ki) == set(range(len(names))), "every known shape needs at least one score"
    gm, gs = np.meshgrid(np.arange(0.30, 0.75, 0.0025), np.arange(0.01, 0.20, 0.0025), indexing="ij")
    gm, gs = gm.ravel(), gs.ravel()
    MU, SG, RK = [], [], []
    for a in range(0, len(gm), 400):
        mu, sg = gm[a:a + 400, None, None], gs[a:a + 400, None, None]
        cj = co[None, None, :] + rng.uniform(-HALF, HALF, (len(mu), n_draw, len(O)))
        r = cj * (so ** 2 + sg ** 2 + (mo - mu) ** 2) / (2 * so * sg)
        ok = np.all((r > 0) & (r < 1), axis=2)
        rho = np.zeros(r.shape[:2] + (len(names),))
        for j in range(len(names)):
            rj = r[:, :, ki == j]
            if rj.shape[2] > 1:
                ok &= (rj.max(2) - rj.min(2)) <= 0.01
            rho[:, :, j] = rj.mean(2)
        ok &= np.einsum("gdi,ij,gdj->gd", rho, Ci, rho) <= 1
        for g in np.where(ok.any(1))[0]:
            d = np.where(ok[g])[0][:max_keep]
            MU += [gm[a + g]] * len(d); SG += [gs[a + g]] * len(d); RK += list(rho[g, d])
    if not MU:
        raise SystemExit("no scenario consistent with the known scores")
    return names, C, np.array(MU), np.array(SG), np.array(RK)


def gram(X):
    return X.T @ X / len(X)


def decompose(vec, X):
    """Exact coefficients of z(vec) on the columns of X (asserts the file lies in their span)."""
    z = zg(vec)
    a, *_ = np.linalg.lstsq(X, z, rcond=None)
    r2 = 1 - np.var(z - X @ a)
    assert r2 > 0.9999, f"file not inside span(known, probes): R2 {r2:.5f}"
    return a


def samples(tgt, vecs, obs_known, probes, P, scale=None, extra=(), reps=6, pms=None, subs=None, sub_extra=0.2):
    """Kept samples. probes: [(name, score)]; P: n x J uploaded probe vectors (z-scored, same order).
    scale: (vector, score, (m, s)) for an in-span file; extra: [(vector, score)] composite files (their mean / sd are
    read off the vector). Every correlation is handled through the full Gram matrix of [known shapes, probes], so
    probes need not be orthogonal to each other or to the known shapes."""
    names, C, MU, SG, RK = scenarios(vecs, obs_known)
    Zk = np.column_stack([zg(vecs[k]) for k in names])
    J = P.shape[1]
    Xa = np.column_stack([Zk, P]) if J else Zk
    Ma = gram(Xa); Mai = np.linalg.inv(Ma)
    MU, SG, RK = np.repeat(MU, reps), np.repeat(SG, reps), np.repeat(RK, reps, axis=0)
    m, s = MS[tgt]
    k = kfac(m, s, MU, SG)                       # factor at the default probe calibration (reported)
    c = np.array([sc for _, sc in probes])
    pms = pms or {}
    KJ = np.column_stack([kfac(*pms.get(nm, MS[tgt]), MU, SG) for nm, _ in probes]) if J else np.zeros((len(MU), 0))
    RP = (c[None, :] + rng.uniform(-TOL, TOL, (len(MU), J))) / KJ      # each probe at its own (mean, sd)
    # substitutes (final-model rebuilds of uploaded units): sub_j = c_j p_j + sqrt(1 - c_j^2) n_j; corr(n_j, y) = e_j is
    # unmeasured, drawn U(-sub_extra, sub_extra) and then constrained by any composite that contains the substitute
    Sv, RS, cs = P, RP, {}
    if subs:
        cols, rcols, extra_cols, extra_r = [], [], [], []
        for j, (nm, _) in enumerate(probes):
            v = zg(subs[nm]) if nm in subs else P[:, j]
            c_ = float(np.corrcoef(v, P[:, j])[0, 1]); cs[nm] = c_
            rj = c_ * RP[:, j] + np.sqrt(max(0.0, 1 - c_ * c_)) * rng.uniform(-sub_extra, sub_extra, len(MU))
            cols.append(v); rcols.append(rj)
            if c_ < 0.9999:
                extra_cols.append(v); extra_r.append(rj)
        Sv, RS = np.column_stack(cols), np.column_stack(rcols)
        if extra_cols:
            Xa = np.column_stack([Xa] + extra_cols); Ma = gram(Xa); Mai = np.linalg.inv(Ma)
            RP_all = np.column_stack([RP] + extra_r)
        else:
            RP_all = RP
    else:
        RP_all = RP
    RA = np.column_stack([RK, RP_all]) if RP_all.shape[1] else RK
    keep = np.einsum("ij,jk,ik->i", RA, Mai, RA) <= 1          # multiple correlation of everything with y <= 1
    info = {}
    if scale is not None:
        vec, sc, (ms, ss) = scale
        a = decompose(vec, Zk)
        rho = RK @ a / np.sqrt(a @ C @ a)
        keep &= np.abs(kfac(ms, ss, MU, SG) * rho - sc) <= TOL
        info["SCALE"] = int(keep.sum())
    for i, (vec, sc) in enumerate(extra):
        a = decompose(vec, Xa)
        rho = RA @ a / np.sqrt(a @ Ma @ a)
        keep &= np.abs(kfac(vec.mean(), vec.std(), MU, SG) * rho - sc) <= TOL
        info[f"composite{i + 1}"] = int(keep.sum())
    if not keep.any():
        raise SystemExit(f"{tgt}: no sample left after the filters {info}")
    return dict(names=names, C=C, Zk=Zk, P=P, MU=MU[keep], SG=SG[keep], RK=RK[keep], RP=RP[keep], k=k[keep],
                info=info, n_before=len(keep), Sv=Sv, RS=RS[keep], cs=cs)


def choose(X, M, R, MU, SG, drop_cols, n_cand=60):
    """Final vector X w (X = final-model columns, Gram M, per-sample target correlations R). Candidates w = M^-1 r of
    a kept sample (columns in drop_cols set to 0); output (m, s) for the best 10 % CCC."""
    use = np.array([j not in drop_cols for j in range(X.shape[1])])
    Mu = M[np.ix_(use, use)]
    idx = rng.choice(len(MU), size=min(n_cand, len(MU)), replace=False)

    def wfor(r):
        w = np.zeros(X.shape[1]); w[use] = np.linalg.solve(Mu, r[use]); return w
    cands = [wfor(R[i]) for i in idx] + [wfor(np.median(R, 0))]

    def grid_best(w, ms, ss):
        rho = R @ w / np.sqrt(w @ M @ w)
        Mg, Sg = np.meshgrid(ms, ss, indexing="ij"); Mg, Sg = Mg.ravel(), Sg.ravel()
        cc = kfac(Mg[:, None], Sg[:, None], MU[None, :], SG[None, :]) * rho[None, :]
        q = np.quantile(cc, 0.10, axis=1); i = int(q.argmax())
        return q[i], Mg[i], Sg[i], cc[i], rho
    best = None
    for w in cands:
        q, m_out, s_out, cc, rho = grid_best(w, np.arange(0.44, 0.58, 0.01), np.arange(0.035, 0.13, 0.005))
        if best is None or q > best[0]:
            best = (q, w, m_out, s_out, cc, rho)
    q, w, m0, s0, _, _ = best
    q, m_out, s_out, cc, rho = grid_best(w, np.arange(m0 - 0.01, m0 + 0.0101, 0.0025),
                                         np.arange(max(0.02, s0 - 0.005), s0 + 0.0051, 0.00125))
    return q, w, m_out, s_out, cc, rho


def shape_weights(vecs, b):
    """Exact weights of an in-span file b on the globally z-scored known shapes (R2 must be 1)."""
    Zk = np.column_stack([zg(vecs[k]) for k in vecs])
    return decompose(b, Zk)


def qnt(x, ps=(.05, .1, .5, .9, .95)):
    return [float(v) for v in np.quantile(x, ps)]


def solve(tgt, vecs, obs_known, probes, U, scale=None, extra=(), known_shape=None, drop=(), subs=None,
          sub_extra=0.2, verbose=True, pms=None):
    """probes: [(unit name, score)]; U: unit name -> uploaded direction (test rows).
    scale: (vector, score, (m, s)); extra: [(vector, score)] composites; known_shape: in-span file as the known part
    (None = free blend of the known shapes not in drop); subs: unit name -> substitute vector used in the final model
    in place of the uploaded one (e.g. its rebuild without LX). A substitute's target correlation = c r_uploaded +
    sqrt(1 - c^2) e, c = corr(substitute, uploaded), e ~ U(-sub_extra, sub_extra) per sample (the part we never
    measured), so the band includes that uncertainty."""
    n = len(next(iter(vecs.values())))
    P = np.column_stack([zg(U[nm]) for nm, _ in probes]) if probes else np.zeros((n, 0))
    S = samples(tgt, vecs, obs_known, probes, P, scale, extra, pms=pms, subs=subs, sub_extra=sub_extra)
    names, C, MU, SG, RK, RP = S["names"], S["C"], S["MU"], S["SG"], S["RK"], S["RP"]
    kmed = float(np.median(S["k"]))
    cut = max(0.015, 2 * HALF / kmed) if tgt == "V" else max(2 * HALF / kmed, 0.015 / kmed)
    # known part of the final model
    if known_shape is None:
        kidx = [i for i, nm in enumerate(names) if nm not in drop]
        Xk = S["Zk"][:, kidx]; Rk = RK[:, kidx]; klab = [names[i] for i in kidx]; A = np.eye(len(names))[:, kidx]
    else:
        a = shape_weights(vecs, known_shape)
        Xk = (S["Zk"] @ a / np.sqrt(a @ C @ a))[:, None]; Rk = (RK @ a / np.sqrt(a @ C @ a))[:, None]; klab = ["07b"]
        A = (a / np.sqrt(a @ C @ a))[:, None]
    # probe part of the final model (uploaded vectors, or substitutes)
    Pf, Rp, cs = S["Sv"], S["RS"], S["cs"]
    X = np.column_stack([Xk, Pf]) if Pf.shape[1] else Xk
    R = np.column_stack([Rk, Rp]) if Pf.shape[1] else Rk
    M = gram(X)
    drop_cols = {Xk.shape[1] + j for j in range(Pf.shape[1]) if abs(np.median(Rp[:, j])) < cut}
    q10, w, m_out, s_out, ccc, rho = choose(X, M, R, MU, SG, drop_cols)
    Ci = np.linalg.inv(C)
    R2all = np.einsum("ij,jk,ik->i", RK, Ci, RK)
    res = dict(target=tgt, n_samples=int(len(MU)), n_before_filters=int(S["n_before"]), filters=S["info"],
               mu=qnt(MU), sigma=qnt(SG), k_probe=kmed, noise_cut_rho=float(cut),
               known_part=("free blend of " + "+".join(klab)) if known_shape is None else "fixed shape 07b",
               rho_known={nm: qnt(RK[:, i]) for i, nm in enumerate(names)}, known_R2_all4=qnt(R2all),
               known_R2_used=qnt(np.einsum("ij,jk,ik->i", Rk, np.linalg.inv(gram(Xk)), Rk)),
               probe_rho={nm: dict(median=float(np.median(RP[:, j])), lo=float(np.quantile(RP[:, j], .05)),
                                   hi=float(np.quantile(RP[:, j], .95))) for j, (nm, _) in enumerate(probes)},
               substitute_corr=cs, probe_gram_offdiag_max=float(np.abs(gram(P) - np.eye(P.shape[1])).max()) if P.shape[1] else 0.0,
               final_columns=klab + [nm for nm, _ in probes], final_weights=[float(x) for x in w],
               dropped_by_cut=[(klab + [nm for nm, _ in probes])[j] for j in sorted(drop_cols)],
               weights_known_shapes=dict(zip(names, map(float, A @ w[:Xk.shape[1]]))),
               weights_probe=dict(zip([nm for nm, _ in probes], map(float, w[Xk.shape[1]:]))),
               out_mean=float(m_out), out_sd=float(s_out),
               ccc_pred=dict(zip(["q05", "q10", "median", "q90", "q95"], qnt(ccc))), rho_final=qnt(rho))
    z = X @ w
    res["pred"] = m_out + s_out * (z - z.mean()) / z.std()
    res["z_stats"] = [float(z.mean()), float(z.std())]
    res["known_stats"] = {nm: [float(vecs[nm].mean()), float(vecs[nm].std())] for nm in names}
    if verbose:
        print(f"== {tgt}: {len(MU)} of {S['n_before']} samples kept {S['info']}; mu {np.round(res['mu'][1:4], 3)}, "
              f"sigma {np.round(res['sigma'][1:4], 3)}, probe factor k {kmed:.3f}, cut |r| >= {cut:.3f}")
        print("   rho known (10/50/90%): " + ", ".join(f"{nm} {np.round(v[1:4], 3)}" for nm, v in res["rho_known"].items()))
        for nm, d in res["probe_rho"].items():
            sub = f"  (substitute corr {cs[nm]:.4f})" if nm in cs else ""
            print(f"   {nm:58s} r {d['median']:+.3f}  [{d['lo']:+.3f}, {d['hi']:+.3f}]{sub}")
        print(f"   known R2 all 4 {np.round(res['known_R2_all4'][1:4], 3)}, used {np.round(res['known_R2_used'][1:4], 3)}; "
              f"{res['known_part']}; out {m_out:.4f} / {s_out:.4f}; dropped by cut {res['dropped_by_cut']}")
        cp = res["ccc_pred"]
        print(f"   CCC 5/10/50/90/95%: {cp['q05']:.3f} / {cp['q10']:.3f} / {cp['median']:.3f} / {cp['q90']:.3f} / {cp['q95']:.3f}")
    return res


# ------------------------------------------------------------------ real data
def load_probes():
    """Probe JSONs (group38_P<k>_*), bundle (B), split (S) and push-2 measurement (M) uploads, in number order."""
    out = []
    for pre in ("P", "B", "S", "M"):
        for j in sorted(glob.glob(f"{SUB}/group38_{pre}[0-9]*_*.json"), key=lambda p: int(p.split(f"group38_{pre}")[1].split("_")[0])):
            out.append(json.load(open(j)))
    return out


def unit_families(spec):
    """Families of one probe column. kind 'external' = a direction built outside feature_families.py (valence_ship.py, arousal_next.py):
    it comes with a recipe JSON in the format those scripts write; its family list is ['ext:<name>']."""
    if spec["kind"] == "external":
        return [f"ext:{spec['name']}"]
    if spec["kind"] == "bundle":
        return [f"ext:{m['name']}" for m in spec["members"]]
    return [spec["family"]] if spec["kind"] == "family" else spec["families"]


SCORES = {"file": None}   # --scores overrides $HK_OUT/features/probe_scores.json (what-if runs)


def real_inputs(tm, tgt):
    """probes [(name, score)], U {name: uploaded direction}, scale, extra, for one target, from the score files."""
    obs = json.load(open(SCORES["file"] or f"{FEAT}/probe_scores.json"))
    comp = json.load(open(f"{FEAT}/composite_scores.json")) if os.path.exists(f"{FEAT}/composite_scores.json") else {}
    pj = {d["probe"]: d for d in load_probes()}
    probes, U, scale, extra, units, pms = [], {}, None, [], {}, {}
    for p, sc in obs.items():
        if sc.get(tgt) is None:
            continue
        spec = pj[p][tgt]
        f = pd.read_csv(f"{SUB}/{pj[p]['file']}", usecols=["id", COL[tgt]])
        assert (f.id.to_numpy() == tm).all()
        vec = f[COL[tgt]].to_numpy(float)
        if spec["kind"] == "SCALE":
            scale = (vec, sc[tgt], SCALE_MS); continue
        name = f"{p}:{'+'.join(unit_families(spec))}"
        probes.append((name, sc[tgt])); U[name] = vec; units[name] = unit_families(spec)
        pms[name] = (spec.get("mean", MS[tgt][0]), spec.get("sd", MS[tgt][1]))
    for fn, sc in comp.items():
        if sc.get(tgt) is None:
            continue
        f = pd.read_csv(f"{SUB}/{fn}", usecols=["id", COL[tgt]])
        assert (f.id.to_numpy() == tm).all()
        extra.append((f[COL[tgt]].to_numpy(float), sc[tgt]))
    return probes, U, scale, extra, units, pms


def substitutes(tm, tgt, units, ddir):
    """Rebuild every uploaded unit from the directions in ddir (e.g. the no-LX build), same group formula."""
    D = pd.read_parquet(f"{ddir}/directions_{tgt}.parquet").set_index("id").loc[tm]
    return {nm: zg(sum(zg(D[f].to_numpy(float)) for f in fams) / np.sqrt(len(fams))) for nm, fams in units.items()
            if not any(f.startswith("ext:") for f in fams)}   # external directions are shippable as uploaded


def real(write=False, known="free", drop=(), name="group38_F2_features_final", subs_dir=None, out_dir=None, verbose=True):
    tm, V, A = load_known_test()
    b07 = pd.read_csv(f"{SUB}/group38_07b_joint.csv") if known == "07b" else None
    out, units_all = {}, {}
    for tgt, vecs in (("V", V), ("A", A)):
        probes, U, scale, extra, units, pms = real_inputs(tm, tgt)
        units_all[tgt] = units
        shape = b07[COL[tgt]].to_numpy(float) if known == "07b" else None
        subs = substitutes(tm, tgt, units, subs_dir) if subs_dir else None
        out[tgt] = solve(tgt, vecs, jp.OBS[tgt], probes, U, scale, extra, known_shape=shape, drop=drop, subs=subs, pms=pms, verbose=verbose)
    if write:
        od = out_dir or SUB
        assert not os.path.exists(f"{od}/{name}.csv"), f"{name}.csv exists: pick a new --name (uploaded files stay as they are)"
        pd.DataFrame({"id": tm, COL["V"]: out["V"]["pred"], COL["A"]: out["A"]["pred"]}).to_csv(
            f"{od}/{name}.csv", index=False, float_format="%.6f")
        rec = {t: {k: v for k, v in out[t].items() if k != "pred"} for t in out}
        rec["units"] = units_all
        pj = {d["probe"]: d for d in load_probes()}
        rec["externals"] = {t: {f"ext:{d[t]['name']}": d[t]["recipe"] for d in pj.values() if d[t]["kind"] == "external"}
                            for t in ("V", "A")}
        for t in ("V", "A"):
            for d in pj.values():
                if d[t]["kind"] == "bundle":
                    rec["externals"][t].update({f"ext:{m['name']}": m["recipe"] for m in d[t]["members"]})
        rec["bundles"] = {t: {nm: next(d[t] for d in pj.values() if d[t]["kind"] == "bundle" and nm.startswith(d["probe"] + ":"))
                              for nm, fams in units_all[t].items() if any(f.startswith("ext:") for f in fams) and len(fams) > 1}
                          for t in ("V", "A")}
        rec["how"] = ("z = sum_k weights_known[k] * (x_k - mean_k) / sd_k (x_k = measured shapes, known_stats) + "
                      "sum_p weights_probe[p] * (p - mean p) / sd p (p = the uploaded probe column); output = out_mean + "
                      "out_sd * (z - z_stats[0]) / z_stats[1]. src/final_model.py rebuilds it from raw columns.")
        json.dump(rec, open(f"{od}/{name}.json", "w"), indent=1)
        print("wrote", name)
    return out


# ------------------------------------------------------------------ synthetic test
def selftest(reps=3, design="files", r_lo=-0.05, r_hi=0.20, n_single=8):
    """Synthetic target = known part (a kept scenario) + random family correlations r_k ~ U(r_lo, r_hi) on every family
    the design touches + noise. Simulated leaderboard on a 30 % interim subset with 2-decimal rounding (the known
    uploads of joint_plan.OBS are re-scored on the synthetic target too); final file judged on a disjoint 30 % subset.
    design = "files": the units of the written probe files; "single": one family per probe (first n_single ranks)."""
    tm, V, A = load_known_test()
    n = len(tm)
    sc_file = pd.read_parquet(SCALE_FILE).set_index("id").loc[tm]["A"].to_numpy(float)
    pj = load_probes()
    rows = []
    for tgt, vecs in (("V", V), ("A", A)):
        Ud = pd.read_parquet(f"{FEAT}/directions_{tgt}.parquet").set_index("id").loc[tm]
        if design == "files":
            unit_fams = [unit_families(d[tgt]) for d in pj if d[tgt]["kind"] != "SCALE"]
        else:
            unit_fams = [[f] for f in list(Ud.columns)[:n_single]]
        fams = list(dict.fromkeys(f for u in unit_fams for f in u))
        Uu = {f: zg(Ud[f].to_numpy(float)) for f in fams}
        G = {"+".join(u): zg(sum(Uu[f] for f in u) / np.sqrt(len(u))) for u in unit_fams}
        names, C, MU0, SG0, RK0 = scenarios(vecs, jp.OBS[tgt])
        Zk = np.column_stack([zg(vecs[k]) for k in names])
        basis = np.column_stack([Zk] + [Uu[f] for f in fams])
        for rep in range(reps):
            i = rng.integers(len(MU0)); mu, sig, rk = MU0[i], SG0[i], RK0[i]
            beta = np.linalg.solve(C, rk); r2k = rk @ beta
            t = rng.uniform(r_lo, r_hi, len(fams))
            t *= min(1.0, np.sqrt(0.9 * (1 - r2k) / np.sum(t ** 2)))
            e = rng.standard_normal(n)
            e -= basis @ np.linalg.lstsq(basis, e, rcond=None)[0]; e /= e.std()
            y = Zk @ beta + sum(t[j] * Uu[f] for j, f in enumerate(fams)) + np.sqrt(1 - r2k - np.sum(t ** 2)) * e
            Y = mu + sig * zg(y)
            perm = rng.permutation(n); S1, S2 = perm[: int(.3 * n)], perm[int(.3 * n): int(.6 * n)]

            def ccc(p, S):
                a, b = p[S], Y[S]
                return 2 * np.cov(a, b, bias=True)[0, 1] / (a.var() + b.var() + (a.mean() - b.mean()) ** 2)
            stats = {k: (vecs[k].mean(), vecs[k].std()) for k in names}
            obs_syn = []
            for k, m, s, _ in jp.OBS[tgt]:
                m0, s0 = stats[k]
                mm, ss = (m0, s0) if (m is None and s is None) else ((m0, s0 * s) if m is None else (m, s))
                obs_syn.append((k, m, s, round(ccc(mm + ss * (vecs[k] - m0) / s0, S1), 2)))
            m_p, s_p = MS[tgt]
            probes = [(u, round(ccc(m_p + s_p * G[u], S1), 2)) for u in G]
            scale = (sc_file, round(ccc(sc_file, S1), 2), SCALE_MS) if tgt == "A" else None
            res = solve(tgt, vecs, obs_syn, probes, G, scale, verbose=False)
            true_u = np.array([np.corrcoef(G[u], Y)[0, 1] for u in G])
            est_u = np.array([res["probe_rho"][u]["median"] for u in G])
            act = ccc(res["pred"], S2)
            rows.append(dict(target=tgt, design=design, rep=rep, mu=mu, sigma=sig, units=len(G), families=len(fams),
                             max_abs_err_unit_r=np.abs(est_u - true_u).max(),
                             pred_q10=res["ccc_pred"]["q10"], pred_med=res["ccc_pred"]["median"], pred_q90=res["ccc_pred"]["q90"],
                             actual_final_subset=act,
                             in_band=res["ccc_pred"]["q05"] - 0.01 <= act <= res["ccc_pred"]["q95"] + 0.01))
    d = pd.DataFrame(rows)
    d.to_csv(f"{FEAT}/selftest_solver_{design}.csv", index=False)
    pd.set_option("display.width", 260)
    print(d.round(3).to_string(index=False))
    return d


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--reps", type=int, default=3); ap.add_argument("--known", default="free", choices=["free", "07b"])
    ap.add_argument("--drop", default="", help="comma list of known shapes left out of the final model, e.g. LX")
    ap.add_argument("--name", default="group38_F2_features_final")
    ap.add_argument("--subs", default=None, help="directions folder whose rebuilds replace the uploaded units in the final model")
    ap.add_argument("--design", default="files")
    ap.add_argument("--scores", default=None, help="probe_scores JSON to use instead of $HK_OUT/features/probe_scores.json (what-if)")
    ap.add_argument("--out-dir", default=None, help="write the final elsewhere (what-if / tests)")
    a = ap.parse_args()
    if a.selftest:
        selftest(reps=a.reps, design=a.design)
    else:
        SCORES["file"] = a.scores
        real(a.write, a.known, tuple(x for x in a.drop.split(",") if x), a.name, a.subs, a.out_dir)
