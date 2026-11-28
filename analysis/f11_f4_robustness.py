"""F11: do the Task 2 conclusions hold when the emotion score is our final Task 1 model F4?  Hi!ckathon #7, group38.

F4 = our final Task 1 model (interim leaderboard CCC 0.60 valence / 0.70 arousal against the organisers' hidden test
targets), scored on every train + test row by ``analysis/f11_score_f4.py``.  F4 = F3 (F10) plus the second round of
measured directions (text students, cue lists, the boilerplate shrink, sitting mood).  F4 is defined for the four
parliaments of train/test, not for Italy.  This script reruns F10 (same engine, rows, units, specifications) with F4
next to T0, T1 (``a_nocue``) and F3:

  1. per-parliament slopes, M0 (raw) to M4 (length + topic + coverage + format era), substantive rows, full span and
     2007-2019, in SD per decade of the parliament's own substantive-row SD;
  2. Gelbach decomposition of the full-span slope (year cluster bootstrap, 999 draws);
  3. the specification curve on the same grid as F7 (10 control sets x 6-7 samples x 2 windows);
  4. the F9 battery (US within-speaker, UK split, Assemblee era handling and break scan);
  5. the "!" checks: F4 arousal without its "!" channels (F4_A_nox, incl. the arousal text students recomputed on the
     text without "!") and without every exclamation / cue channel (F4_A_strict); valence without the skeleton
     direction (F4_V_noskel) and without every text student (F4_V_notext); in the two French chambers, the trends on
     rows without any "!".

Run (after analysis/f10_score_f3.py and analysis/f11_score_f4.py): python analysis/f11_f4_robustness.py   (about 15 s, about 3 GB peak)
Writes figures/F11_f4_robustness.png and figures/data/F11_f4_*.csv|json.
"""
from __future__ import annotations

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_trends as FT  # noqa: E402
import f9_sensitivity as F9  # noqa: E402
import xp  # noqa: E402

from paths import SCORES as SCORE_DIR  # noqa: E402

SCORES = os.path.join(SCORE_DIR, "scores_F4.parquet")       # written by analysis/f11_score_f4.py
SCORES_F3 = os.path.join(SCORE_DIR, "scores_F3.parquet")    # written by analysis/f10_score_f3.py
OUT = ["T0_A", "T1_A_nocue", "F3_A", "F4_A", "F4_A_nox", "F4_A_strict",
       "T0_V", "T1_V", "F3_V", "F4_V", "F4_V_noskel", "F4_V_notext"]
LABEL = {"T0_A": ("T0", "A"), "T1_A_nocue": ("T1", "A"), "F3_A": ("F3", "A"), "F4_A": ("F4", "A"),
         "F4_A_nox": ("F4 without '!'", "A"), "F4_A_strict": ("F4 strict", "A"), "T0_V": ("T0", "V"),
         "T1_V": ("T1", "V"), "F3_V": ("F3", "V"), "F4_V": ("F4", "V"), "F4_V_noskel": ("F4 without skeleton", "V"),
         "F4_V_notext": ("F4 without text students", "V")}
STAMP = ("FULL DATA - train+test 1,242,708 rows, four parliaments (F4 is not defined for Italy); substantive rows "
         "(at least 20 words, not procedural, at least 1 lexicon word). F4 = our final Task 1 model (interim leaderboard "
         "CCC 0.60 V / 0.70 A); F3 = the previous one (0.57 / 0.68); T0 = NRC means; T1 = theory-fixed lexicon score, "
         "arousal without cue points.")
VCOL = {"T0": "#0072B2", "T1": "#56B4E9", "F3": "#999999", "F4": "#D55E00", "F4 without '!'": "#E69F00",
        "F4 strict": "#CC79A7", "F4 without skeleton": "#009E73", "F4 without text students": "#000000"}
VMARK = {"T0": "o", "T1": "s", "F3": "x", "F4": "D", "F4 without '!'": "^", "F4 strict": "v",
         "F4 without skeleton": "P", "F4 without text students": "*"}


def load(parl: str) -> pd.DataFrame:
    """FT base sample + F4 and F3 scores + the "!" columns, joined on (id, split); month index ``t`` as in F9."""
    d = FT.load(parl)
    s = (pl.scan_parquet(SCORES).filter(pl.col("source") == parl)
         .select("id", "split", "F4_V", "F4_V_noskel", "F4_V_notext", "F4_A", "F4_A_nox", "F4_A_strict")
         .collect().to_pandas())
    s3 = (pl.scan_parquet(SCORES_F3).filter(pl.col("source") == parl).select("id", "split", "F3_V", "F3_A")
          .collect().to_pandas())
    s = s.merge(s3, on=["id", "split"], how="left")
    fr = (pl.scan_parquet(os.path.join(FT.ART, "frame_full.parquet")).filter(pl.col("source") == parl)
          .select(pl.col("id").cast(pl.Utf8), "split", "exclamation_present", "native_exclamation_sentence_fraction")
          .collect().to_pandas())
    n0 = len(d)
    d = d.merge(s, on=["id", "split"], how="left").merge(fr, on=["id", "split"], how="left")
    assert len(d) == n0
    miss = d[["F3_A", "F3_V", "F4_A", "F4_V"]].isna().any(axis=1)
    assert miss.sum() == 0, f"{parl}: {miss.sum()} rows without F3 / F4"
    d["t"] = d["year"] * 12 + d["month"].fillna(6).astype(int) - 1
    return d


def slope_rows(e: xp.YearXP, names: list[str], sd: np.ndarray, **kw) -> list[dict]:
    r = e.ols(names)
    rows = []
    for j, c in enumerate(OUT):
        ver, axn = LABEL[c]
        rows.append(dict(**kw, version=ver, outcome=axn, col=c, **FT._slope_row(r, names, j, sd[j])))
    return rows


def analyse(parl: str, rng: np.random.Generator) -> dict:
    d = load(parl)
    X, Y, yrs = FT.design(d), d[OUT].to_numpy(np.float64), d["year"].to_numpy()
    sm = FT.samples(d)
    sub = sm[FT.MAIN_SAMPLE]
    base = xp.YearXP(yrs[sub], X[sub], Y[sub], FT.XN, OUT)
    sd = base.total_sd()
    era_cols = [c for c in base.usable(["const"] + FT.ERA) if c != "const"]
    res = {"slopes": [], "gelbach": [], "spec": [], "excl": [], "years": [], "corr": []}
    # ---- correlations between the scores (substantive rows)
    C = np.corrcoef(Y[sub].T)
    for i, a in enumerate(OUT):
        for j, b in enumerate(OUT):
            if i < j:
                res["corr"].append(dict(source=parl, a=a, b=b, r=C[i, j]))
    excl_frac = d["native_exclamation_sentence_fraction"].to_numpy(float)[sub]
    for j, c in enumerate(OUT):
        res["corr"].append(dict(source=parl, a=c, b="share of '!' sentences", r=np.corrcoef(Y[sub, j], excl_frac)[0, 1]))
    # ---- 1 + 3: slopes over windows x samples x controls (nested models on the main sample)
    for wname, (lo, hi) in FT.WINDOWS.items():
        wmask = (yrs >= lo) & (yrs <= hi)
        for sname, smask in sm.items():
            m = wmask & smask
            if len(np.unique(yrs[m])) < 5:
                continue
            Xm, Ym = X[m], Y[m]
            if sname == "substantive within-speaker":
                Xm, Ym = FT.within_speaker(Xm, Ym, d["speaker"].to_numpy()[m])
            e = xp.YearXP(yrs[m], Xm, Ym, FT.XN, OUT)
            ctrl_sets = {k: v for k, v in FT.SPEC_CONTROLS.items() if not (k.endswith("+era") and not era_cols)}
            if sname == FT.MAIN_SAMPLE:
                ctrl_sets.update(FT.MODELS)
            for cname, ctrl in ctrl_sets.items():
                extra = FT.RT if (sname.startswith("all rows") and cname != "none") else []
                names = e.usable(["const", "dec"] + ctrl + extra)
                kw = dict(source=parl, window=wname, sample=sname, controls=cname,
                          year_min=int(yrs[m].min()), year_max=int(yrs[m].max()))
                rows = slope_rows(e, names, sd, **kw)
                if cname in FT.SPEC_CONTROLS:
                    res["spec"] += rows
                if sname == FT.MAIN_SAMPLE and cname in FT.MODELS:
                    res["slopes"] += [{**r, "model": cname} for r in rows]
                if sname == "substantive within-speaker" and cname == "length+topic+coverage":
                    res["slopes"] += [{**r, "model": "within-speaker, length+topic+coverage"} for r in rows]
            # ---- 2: Gelbach on the main sample
            if sname == FT.MAIN_SAMPLE:
                groups = {"length": e.usable(FT.LEN), "topic": e.usable(FT.THL), "coverage": FT.COV}
                if era_cols:
                    groups["format era"] = [c for c in e.usable(["const"] + FT.ERA) if c != "const"]
                g0 = e.gelbach(["const", "dec"], groups, "dec")
                draws = [e.gelbach(["const", "dec"], groups, "dec", w) for w in e.boot_weights(FT.N_BOOT, rng)]
                for j, c in enumerate(OUT):
                    ver, axn = LABEL[c]
                    row = dict(source=parl, version=ver, outcome=axn, col=c, window=wname, sd=sd[j])
                    vals = {"raw_slope": (g0["base"][j], [x["base"][j] for x in draws]),
                            "adjusted_slope": (g0["full"][j], [x["full"][j] for x in draws])}
                    for gname in groups:
                        vals[f"explained_by_{gname}"] = (g0["contrib"][gname][j], [x["contrib"][gname][j] for x in draws])
                    for k, (est, bs) in vals.items():
                        row[f"{k}_sd"] = est / sd[j]
                        lo_, hi_ = np.percentile(bs, [2.5, 97.5])
                        row[f"{k}_sd_lo"], row[f"{k}_sd_hi"] = lo_ / sd[j], hi_ / sd[j]
                    res["gelbach"].append(row)
    # ---- 5: French chambers, rows with / without "!" (substantive), M0 and M4, full span and 2007-2019
    if parl in ("assemblee", "senat"):
        nox = d["exclamation_present"].to_numpy() == 0
        for wname, (lo, hi) in FT.WINDOWS.items():
            wmask = (yrs >= lo) & (yrs <= hi)
            for sname, smask in (("substantive, all", sub), ("substantive, no '!' in the row", sub & nox),
                                 ("substantive, with '!'", sub & ~nox)):
                m = wmask & smask
                e = xp.YearXP(yrs[m], X[m], Y[m], FT.XN, OUT)
                for cname in ("M0 raw", FT.MAIN):
                    names = e.usable(["const", "dec"] + FT.MODELS[cname])
                    res["excl"] += slope_rows(e, names, sd, source=parl, window=wname, sample=sname, controls=cname,
                                              n_rows=int(m.sum()))
        g = pd.DataFrame({"year": yrs[sub], "excl": (~nox[sub]).astype(float), "frac": d["native_exclamation_sentence_fraction"].to_numpy(float)[sub]})
        res["excl_share"] = (g.groupby("year").agg(share_rows_with_excl=("excl", "mean"), mean_excl_sentence_share=("frac", "mean"))
                             .reset_index().assign(source=parl).to_dict("records"))
    # ---- raw yearly means, z on the parliament's own scale (substantive rows)
    ys = pd.DataFrame(Y[sub], columns=OUT).assign(year=yrs[sub])
    gy = ys.groupby("year")
    mu = Y[sub].mean(axis=0)
    zt = (gy[OUT].mean() - mu) / sd
    zt["n"] = gy.size()
    for yr, r in zt.iterrows():
        for c in OUT:
            ver, axn = LABEL[c]
            res["years"].append(dict(source=parl, year=int(yr), n=int(r["n"]), version=ver, outcome=axn, col=c, z_raw=r[c]))
    res["sd"] = {c: float(s) for c, s in zip(OUT, sd)}
    res["n_sub"] = int(sub.sum())
    return res


def f9_battery() -> tuple[pd.DataFrame, dict]:
    """f9_sensitivity's checks with F4 (and F3) as outcomes (its load / OUT / LABEL replaced; nothing else changed)."""
    F9.OUT, F9.LABEL, F9.load = OUT, LABEL, load
    out, ex = [], {}
    for p in FT.PARL4:
        F9.analyse(p, out, ex)
    return pd.DataFrame(out), ex


def spec_summary(spec: pd.DataFrame) -> pd.DataFrame:
    rows = []
    groups = {v: [v] for v in VCOL} | {"T0+T1 (Task 2 basis)": ["T0", "T1"]}
    for (p, axn), s in spec.groupby(["source", "outcome"]):
        for gname, vers in groups.items():
            for samp, sm_ in (("every sample", s["sample"].notna()), ("substantive samples", ~s["sample"].str.startswith("all rows")),
                              ("all rows", s["sample"].str.startswith("all rows"))):
                q = s[s.version.isin(vers) & sm_]
                if not len(q):
                    continue
                rows.append(dict(source=p, outcome=axn, versions=gname, samples=samp, n_specs=len(q),
                                 share_pos_sig=float((q.sd_lo > 0).mean()), share_neg_sig=float((q.sd_hi < 0).mean()),
                                 median_slope_sd=float(q.slope_sd.median())))
    return pd.DataFrame(rows)


def dump(df: pd.DataFrame, name: str, note: str) -> None:
    df.to_csv(os.path.join(FT.DATA_DIR, f"{name}.csv"), index=False)
    with open(os.path.join(FT.DATA_DIR, f"{name}.json"), "w") as fh:
        json.dump({"status": STAMP, "note": note, "name": name,
                   "rows": json.loads(df.to_json(orient="records", double_precision=6))}, fh)


def figure(sl: pd.DataFrame, yrs: pd.DataFrame, exc: pd.DataFrame) -> pd.DataFrame:
    """(a) arousal and (b) valence slopes, M4, per parliament and score; (c) Assemblee yearly means; (d) French rows
    without any '!'.  Returns the plotted points (the figure's data file)."""
    fig = plt.figure(figsize=(15, 9.6))
    gs = fig.add_gridspec(2, 2, hspace=.42, wspace=.28)
    pts = []
    for k, (axn, vers) in enumerate((("A", ["T0", "T1", "F3", "F4", "F4 without '!'", "F4 strict"]), ("V", ["T0", "T1", "F3", "F4", "F4 without text students"]))):
        a = fig.add_subplot(gs[0, k])
        off = np.linspace(-.3, .3, len(vers))
        for i, p in enumerate(FT.PARL4):
            for o, v in zip(off, vers):
                r = sl[(sl.source == p) & (sl.version == v) & (sl.outcome == axn) & (sl.window == "full span")
                       & (sl.model == FT.MAIN)]
                if not len(r):
                    continue
                r = r.iloc[0]
                a.errorbar(r.slope_sd, i + o, xerr=[[r.slope_sd - r.sd_lo], [r.sd_hi - r.slope_sd]], fmt=VMARK[v],
                           ms=5, color=VCOL[v], lw=1.2, label=v if i == 0 else None)
                pts.append(dict(panel="a" if axn == "A" else "b", source=p, version=v, outcome=axn, model="M4",
                                window="full span", slope_sd=r.slope_sd, sd_lo=r.sd_lo, sd_hi=r.sd_hi))
        a.set_yticks(range(4))
        a.set_yticklabels([FT.PARL_LABEL[p] for p in FT.PARL4])
        a.invert_yaxis()
        a.axvline(0, color="#444", lw=.8)
        a.set_xlabel("slope, SD per decade (M4: length + topic + coverage + format era; 95% CI clustered by year)")
        a.set_title(f"({'a' if axn == 'A' else 'b'}) {'Arousal' if axn == 'A' else 'Valence'}: trend by score",
                    fontsize=9)
        a.legend(fontsize=7, loc="lower right" if axn == "A" else "upper right")
    # (c) Assemblee yearly raw means
    a = fig.add_subplot(gs[1, 0])
    for v in ("T0", "F3", "F4", "F4 without '!'", "F4 strict"):
        q = yrs[(yrs.source == "assemblee") & (yrs.version == v) & (yrs.outcome == "A")].sort_values("year")
        a.plot(q.year, q.z_raw, "-", marker=VMARK[v], ms=4, lw=1.4, color=VCOL[v], label=f"{v} arousal")
        pts += [dict(panel="c", source="assemblee", version=v, outcome="A", year=int(y), z_raw=z) for y, z in zip(q.year, q.z_raw)]
    lo_ = a.get_ylim()[0]
    for x, lab in ((2013.42, "Jun 2013: stage\ndirections vanish"), (2022.48, "Jun 2022: new\nlegislature")):
        a.axvline(x, color="#666", lw=.7, ls=":")
        a.text(x - .15, lo_ + .01, lab, fontsize=6.5, va="bottom", ha="right", color="#444")
    a.axhline(0, color="#999", lw=.5)
    a.set_ylabel("z (Assemblee's own speech-level SD)")
    a.xaxis.set_major_locator(FT.MaxNLocator(integer=True, nbins=8))
    a.set_title("(c) Assemblee: raw yearly arousal, substantive speeches", fontsize=9)
    a.legend(fontsize=7, loc="upper center")
    # (d) French chambers: all rows vs rows without any "!" (M4, full span)
    a = fig.add_subplot(gs[1, 1])
    k, yt, yl = 0, [], []
    for p in ("assemblee", "senat"):
        for samp, slab in (("substantive, all", "all rows"), ("substantive, no '!' in the row", "rows without '!'")):
            for o, v in zip(np.linspace(-.3, .3, 5), ("T0", "T1", "F3", "F4", "F4 without '!'")):
                r = exc[(exc.source == p) & (exc["sample"] == samp) & (exc.version == v) & (exc.outcome == "A")
                        & (exc.window == "full span") & (exc.controls == FT.MAIN)]
                if not len(r):
                    continue
                r = r.iloc[0]
                a.errorbar(r.slope_sd, k + o, xerr=[[r.slope_sd - r.sd_lo], [r.sd_hi - r.slope_sd]], fmt=VMARK[v], ms=5,
                           color=VCOL[v], lw=1.2, label=v if k == 0 else None)
                pts.append(dict(panel="d", source=p, sample=samp, version=v, outcome="A", model="M4", window="full span",
                                slope_sd=r.slope_sd, sd_lo=r.sd_lo, sd_hi=r.sd_hi))
            yt.append(k)
            yl.append(f"{FT.PARL_LABEL[p]}\n{slab}")
            k += 1
        k += .4
    a.set_yticks(yt)
    a.set_yticklabels(yl, fontsize=7.5)
    a.invert_yaxis()
    a.axvline(0, color="#444", lw=.8)
    a.set_xlabel("arousal slope, SD per decade (M4; 95% CI clustered by year)")
    a.set_title("(d) French chambers, substantive speeches: all rows vs rows without any '!'", fontsize=9)
    a.legend(fontsize=7, loc="lower right")
    fig.suptitle("F11  Task 2 trends with our final Task 1 model F4 as the emotion score, next to F3 and the lexicon scores T0 / T1",
                 fontweight="bold", fontsize=10.5)
    fig.text(0.01, 0.005, STAMP + "  F4 without '!' = F4 arousal with its '!' channels set to 0 and its text students "
             "read without '!'; F4 strict = also its content model of '!' and the cue points.", fontsize=6, color="#555",
             ha="left", va="bottom", wrap=True)
    fig.savefig(os.path.join(FT.FIG, "F11_f4_robustness.png"), bbox_inches="tight")
    plt.close(fig)
    return pd.DataFrame(pts)


if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(FT.SEED)
    acc = {k: [] for k in ("slopes", "gelbach", "spec", "excl", "years", "corr", "excl_share")}
    sds = []
    for p in FT.PARL4:
        o = analyse(p, rng)
        for k in acc:
            acc[k] += o.get(k, [])
        sds.append(dict(source=p, n_substantive=o["n_sub"], **{f"sd_{c}": v for c, v in o["sd"].items()}))
        print(f"{p}: done ({time.time() - t0:.0f}s)", flush=True)
    df = {k: pd.DataFrame(v) for k, v in acc.items()}
    f9res, f9ex = f9_battery()
    summ = spec_summary(df["spec"])
    pts = figure(df["slopes"], df["years"], df["excl"])
    dump(pts, "F11_f4_robustness", "points of figures/F11_f4_robustness.png: (a, b) M4 slopes in SD per decade with "
         "year-clustered 95% CIs; (c) Assemblee raw yearly z; (d) French chambers, all substantive rows vs rows without '!'")
    dump(df["slopes"], "F11_f4_slopes", "M0-M4 + within-speaker slopes per decade, substantive rows, year-clustered 95% CI")
    dump(df["gelbach"], "F11_f4_gelbach", "Gelbach 2016 in SD per decade; CIs = year (cluster) bootstrap (999)")
    dump(summ, "F11_f4_spec_summary", "specification curve shares (CI > 0 / CI < 0) on the F7 grid, per score")
    dump(df["excl"], "F11_f4_excl_rows", "French chambers: slopes on all substantive rows / rows without '!' / with '!'")
    dump(df["excl_share"], "F11_f4_excl_share", "French chambers: yearly share of substantive rows with '!'")
    dump(df["years"], "F11_f4_year_means", "raw yearly means, z on the parliament's own substantive-row scale")
    dump(df["corr"], "F11_f4_corr", "Pearson correlations between the scores, substantive rows")
    dump(pd.DataFrame(sds), "F11_f4_sd", "speech-level SD of each score, substantive rows")
    dump(f9res, "F11_f4_f9_battery", "f9_sensitivity checks with F4 (+ F3, T0, T1) as outcomes")
    dump(f9ex["breaks"], "F11_f4_assemblee_breaks", "Assemblee monthly series after Jun 2013, break scan + candidate steps")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    s = df["slopes"]
    print(s[(s.window == "full span") & s.model.isin(["M0 raw", FT.MAIN, "within-speaker, length+topic+coverage"])]
          [["source", "version", "outcome", "model", "slope_sd", "sd_lo", "sd_hi", "G", "N"]].round(3).to_string())
    print(s[(s.window == "2007-2019") & (s.model == FT.MAIN)][["source", "version", "outcome", "slope_sd", "sd_lo", "sd_hi"]].round(3).to_string())
    g = df["gelbach"]
    print(g[g.window == "full span"].drop(columns=["col"]).round(3).to_string())
    print(summ[summ.samples == "every sample"].round(3).to_string())
    print(df["excl"][(df["excl"].window == "full span")][["source", "sample", "controls", "version", "outcome", "slope_sd", "sd_lo", "sd_hi", "n_rows"]].round(3).to_string())
    print(pd.DataFrame(acc["excl_share"]).round(3).to_string())
    print(f9res[["source", "check", "version", "outcome", "window", "sample", "controls", "slope_sd", "sd_lo", "sd_hi"]].round(3).to_string())
    br = f9ex["breaks"]
    print(br[br.kind != "scan"].round(3).to_string())
    sc = br[br.kind == "scan"]
    print(sc.loc[sc.groupby(["version", "outcome"]).sse.idxmin()].round(3).to_string())
    print(df["corr"].round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")
