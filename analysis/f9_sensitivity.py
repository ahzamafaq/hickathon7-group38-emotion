"""F9: sensitivity checks of the main trends.  Hi!ckathon #7, group38.

Everything here reuses the regression engine of full_trends.py (``xp.YearXP``: OLS from per-year cross products, CR1
by year, t(G-1)) and the same frames.  It adds a third score that is built differently from T0/T1:

  **T4c x** = our T4c *unshrunk* mean (``x_a`` / ``x_v`` in ``scores_T4c.parquet``): the organisers' NRC
  mean plus corrections measured with a lexicon recovered from the data.  The corrections remove US speaker names and
  "(revise and extend)" notes, remove French stage directions (every parenthesis in Assemblee rows up to 2013,
  keyword-matched parentheses later), weight words outside the neutral band twice and weight sentences by length
  (valence also gets the negation rule).  So T4c x is "the text without names and stage directions", but not ONLY that.

Checks (all on substantive rows unless the sample says otherwise; slopes in SD per decade of the parliament's own
substantive-row SD; controls "L+T+C" = length bins + 10 loose theme flags + lexicon coverage, as in M3):
  1. **Assemblee era handling**: no era dummy / mid-2013 dummy only / 2013 + 2021 (= M4, main) /
     2013 + June-2022 legislature step / 2013 + 2021 + June-2022, in four windows (full span, 2007-2019, 2007-2021,
     and inside one era).  T0, T1 (a_nocue), T4c x.
  2. **Assemblee: where is the late step?**  Monthly means 2013-06..2024 (substantive rows, adjusted for length bins,
     topics and coverage, no era terms): one-break scan over every month 2016-01..2023-12 (level step, with a linear
     trend), and a model with both candidate steps (Jan 2021 "numbering" era vs Jun 2022 new legislature).
  3. **US with speaker names removed**: T0 / T1 / T4c x, M3, full span; within-speaker; all rows.
  4. **UK split**: 1988-2009 vs 2010-2019, arousal and valence.
  5. **Every parliament with T4c x** (T0 and T1 are near-duplicates, T4c is the different score), M3/M4,
     substantive rows and all rows (+ row-type dummies).
  6. **Legislature means of the Algan-style share**, from ``F1b_share_emotional``.

Run: python analysis/f9_sensitivity.py   (~1 min, < 1.5 GB)
Writes figures/F9_full_sensitivity.png and figures/data/F9_full_sensitivity|F9_full_assemblee_breaks|
F9_full_assemblee_years|F9_full_legislature_share .csv/.json
"""
from __future__ import annotations

import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import full_trends as FT  # noqa: E402
import xp  # noqa: E402
from paths import SCORES as SCORE_DIR  # noqa: E402

OUT = ["T0_A", "T1_A_nocue", "X4_A", "T0_V", "T1_V", "X4_V"]     # X4 = T4c unshrunk mean x
LABEL = {"T0_A": ("T0", "A"), "T1_A_nocue": ("T1", "A"), "X4_A": ("T4c x", "A"),
         "T0_V": ("T0", "V"), "T1_V": ("T1", "V"), "X4_V": ("T4c x", "V")}
LTC = FT.LEN + FT.THL + FT.COV
EXTRA = ["d2013", "d2021", "leg16"]
XN = FT.XN + EXTRA
LEG16 = 2022 * 12 + 6 - 1          # month index of June 2022 (XVIth legislature opens 28 June 2022)
ERA_SPECS = {"no era dummy": [], "mid-2013 dummy only": ["d2013"], "2013 + 2021 dummies (M4, main)": ["era2", "era3"],
             "2013 + June-2022 legislature step": ["d2013", "leg16"],
             "2013 + 2021 + June-2022": ["era2", "era3", "leg16"]}


def load(parl: str) -> pd.DataFrame:
    """Base sample of one parliament (FT.load) + T4c unshrunk means joined on (id, split)."""
    d = FT.load(parl)
    x = (pl.scan_parquet(os.path.join(SCORE_DIR, "scores_T4c.parquet")).filter(pl.col("source") == parl)
         .select(pl.col("id").cast(pl.Utf8), "split", pl.col("x_a").alias("X4_A"), pl.col("x_v").alias("X4_V"))
         .collect().to_pandas())
    d = d.merge(x, on=["id", "split"], how="left")
    miss = d[["X4_A", "X4_V"]].isna().any(axis=1)
    print(f"{parl}: {len(d):,} rows, T4c x missing on {miss.mean() * 100:.2f} % (dropped)", flush=True)
    d = d[~miss].reset_index(drop=True)
    d["t"] = d["year"] * 12 + d["month"].fillna(6).astype(int) - 1
    return d


def design(d: pd.DataFrame) -> np.ndarray:
    era = d["format_era"].to_numpy()
    extra = [(era >= 2).astype(float), (era == 3).astype(float), (d["t"].to_numpy() >= LEG16).astype(float)]
    return np.column_stack([FT.design(d), *extra])


def slope(e: xp.YearXP, ctrl: list[str], sd: np.ndarray) -> dict[str, dict]:
    """Year-clustered slope of every outcome on ``dec`` + ``ctrl`` (constant columns dropped)."""
    names = e.usable(["const", "dec"] + ctrl)
    r = e.ols(names)
    return {c: FT._slope_row(r, names, j, sd[j]) for j, c in enumerate(OUT)}


def rows_for(out: list, parl: str, check: str, res: dict, **kw) -> None:
    for c, r in res.items():
        ver, axn = LABEL[c]
        out.append(dict(source=parl, check=check, version=ver, outcome=axn, **kw, **r))


def analyse(parl: str, out: list, extras: dict) -> None:
    d = load(parl)
    X, Y, yrs = design(d), d[OUT].to_numpy(np.float64), d["year"].to_numpy()
    sub = (d["row_type"] == "substantive").to_numpy()
    sd = xp.YearXP(yrs[sub], X[sub], Y[sub], XN, OUT).total_sd()
    era_ok = parl == "assemblee"
    main_era = ["era2", "era3"] if era_ok else []

    def fit(mask, ctrl, check, window, sample, controls, within=False):
        Xm, Ym = X[mask], Y[mask]
        if within:
            Xm, Ym = FT.within_speaker(Xm, Ym, d["speaker"].to_numpy()[mask])
        if len(np.unique(yrs[mask])) < 5:
            return
        e = xp.YearXP(yrs[mask], Xm, Ym, XN, OUT)
        rows_for(out, parl, check, slope(e, ctrl, sd), window=window, sample=sample, controls=controls,
                 year_min=int(yrs[mask].min()), year_max=int(yrs[mask].max()))

    full = np.ones(len(d), bool)
    # 5. every parliament: main model, T0 / T1 / T4c x, substantive vs all rows (+ row-type dummies)
    fit(sub, LTC + main_era, "main model, three scores", "full span", "substantive", "L+T+C" + ("+era (M4)" if era_ok else " (M3)"))
    fit(full, LTC + main_era + FT.RT, "main model, three scores", "full span", "all rows (+row-type dummies)",
        "L+T+C" + ("+era" if era_ok else "") + "+row type")
    fit(sub & (yrs >= 2007) & (yrs <= 2019), LTC + main_era, "main model, three scores", "2007-2019", "substantive",
        "L+T+C" + ("+era (M4)" if era_ok else " (M3)"))
    if parl == "us_congress":                                       # 3. names removed + within speaker
        has = sub & d["speaker"].notna().to_numpy()
        fit(has, LTC, "US speaker names", "full span", "substantive within-speaker", "L+T+C (M3)", within=True)
    if parl == "uk_commons":                                        # 4. UK split
        for w, (lo, hi) in {"1988-2009": (1988, 2009), "2010-2019": (2010, 2019)}.items():
            fit(sub & (yrs >= lo) & (yrs <= hi), LTC, "UK split", w, "substantive", "L+T+C (M3)")
    if parl == "assemblee":                                         # 1. era handling
        era = d["format_era"].to_numpy()
        wins = {"full span": full, "2007-2019": (yrs <= 2019), "2007-2021": (yrs <= 2021)}
        for w, wm in wins.items():
            for cname, ec in ERA_SPECS.items():
                fit(sub & wm, LTC + ec, "Assemblee era handling", w, "substantive", cname)
        fit(sub & (era == 1), LTC, "Assemblee era handling", "inside era 1 (2007-May 2013)", "substantive", "no era dummy")
        fit(sub & (era == 2), LTC, "Assemblee era handling", "inside era 2 (Jun 2013-2020)", "substantive", "no era dummy")
        fit(sub & (era >= 2) & (yrs <= 2021), LTC, "Assemblee era handling", "Jun 2013-2021 (no break inside)",
            "substantive", "no era dummy")
        extras.update(assemblee_breaks(d[sub], sd))


def assemblee_breaks(s: pd.DataFrame, sd: np.ndarray) -> dict:
    """Monthly mix-adjusted series (no era terms) + one-break scan and two-candidate model after mid-2013."""
    Z = pd.get_dummies(s["len_bin"].astype(str), drop_first=True).astype(float)
    Z = sm.add_constant(pd.concat([Z, s[FT.THL].astype(float), s[["nrc_word_coverage"]].astype(float)], axis=1)
                        .to_numpy(float))
    adj = {}
    for j, c in enumerate(OUT):
        y = s[c].to_numpy(float)
        b = np.linalg.lstsq(Z, y, rcond=None)[0]
        r = y - Z[:, 1:] @ b[1:]                                     # mix effects removed, level kept
        adj[c] = (r - r.mean()) / sd[j]                              # z on the parliament's own scale
    m = pd.DataFrame(adj).assign(t=s["t"].to_numpy()).groupby("t")
    mm = m.mean()
    mm["n"] = m.size()
    mm = mm[mm.n >= 30]
    years = s.groupby("year")
    ytab = pd.DataFrame({c: years[c].mean() for c in OUT})
    ytab = ((ytab - s[OUT].mean()) / sd).assign(n=years.size()).reset_index()
    ytab = ytab.melt(id_vars=["year", "n"], var_name="col", value_name="z_raw")
    ytab["version"], ytab["outcome"] = zip(*ytab["col"].map(LABEL))
    rows = []
    post = mm[mm.index >= 2013 * 12 + 5]                             # from June 2013 (after the stage-direction break)
    tt = (post.index.to_numpy() - post.index.min()) / 120.0
    for c in OUT:
        y = post[c].to_numpy()
        ver, axn = LABEL[c]
        for k in range(2016 * 12, 2024 * 12):
            step = (post.index.to_numpy() >= k).astype(float)
            if step.sum() < 12 or (1 - step).sum() < 12:
                continue
            r = sm.OLS(y, sm.add_constant(np.column_stack([tt, step]))).fit()
            rows.append(dict(kind="scan", version=ver, outcome=axn, break_year=k // 12, break_month=k % 12 + 1,
                             step_sd=r.params[2], sse=float(r.ssr), n_months=len(y)))
        for nm, cols in {"Jan 2021 only": [2021 * 12], "Jun 2022 only": [LEG16], "both": [2021 * 12, LEG16]}.items():
            S = np.column_stack([(post.index.to_numpy() >= k).astype(float) for k in cols])
            r = sm.OLS(y, sm.add_constant(np.column_stack([tt, S]))).fit(cov_type="HAC", cov_kwds={"maxlags": 6})
            for i, k in enumerate(cols):
                rows.append(dict(kind=f"candidates: {nm}", version=ver, outcome=axn, break_year=k // 12,
                                 break_month=k % 12 + 1, step_sd=r.params[2 + i], step_lo=r.conf_int()[2 + i][0],
                                 step_hi=r.conf_int()[2 + i][1], sse=float(r.ssr), n_months=len(y)))
    series = mm.reset_index().melt(id_vars=["t", "n"], var_name="col", value_name="z_adj_no_era")
    series["year"], series["month"] = series.t // 12, series.t % 12 + 1
    series["version"], series["outcome"] = zip(*series["col"].map(LABEL))
    return {"breaks": pd.DataFrame(rows), "years": ytab.drop(columns="col"),
            "monthly": series.drop(columns=["col", "t"])}


def legislature_share() -> pd.DataFrame:
    """Algan-style share per Assemblee legislature (row-weighted mean of the yearly shares; years assigned to the
    legislature that holds most of them: XIII 2007-11, XIV 2012-16, XV 2017-21, XVI 2022-24 (XVI + start of XVII))."""
    b = pd.read_csv(os.path.join(FT.ROOT, "figures", "data", "F1b_share_emotional.csv"))      # made by f1b_share_emotional.py
    b = b[(b.source == "assemblee") & b.score.str.contains("arousal")]
    leg = pd.cut(b.year, [2006, 2011, 2016, 2021, 2024], labels=["XIII (2007-11)", "XIV (2012-16)", "XV (2017-21)",
                                                                  "XVI (2022-24)"])
    g = b.assign(leg=leg, k=b.share * b.n).groupby(["score", "leg"], observed=True)
    return (g.k.sum() / g.n.sum()).rename("share").reset_index().assign(n=g.n.sum().to_numpy())


def figure(res: pd.DataFrame, ex: dict) -> None:
    fig = plt.figure(figsize=(18, 10.5))
    gs = fig.add_gridspec(2, 2, hspace=.4, wspace=.62, width_ratios=[1, 1.45])
    # (a) Assemblee yearly raw z, three scores, with the candidate breaks
    a = fig.add_subplot(gs[0, 0])
    yt = ex["years"]
    for (ver, col, ls) in (("T0", FT.COLOR["assemblee"], "-"), ("T1", "#222", "--"), ("T4c x", "#E69F00", "-.")):
        s = yt[(yt.version == ver) & (yt.outcome == "A")]
        a.plot(s.year, s.z_raw, ls, marker="o", ms=3, color=col, label=f"{ver} arousal (raw yearly mean)")
    for x, lab in ((2013.42, "Jun 2013: stage\ndirections vanish"), (2021.0, "2021: numbering\nchange"),
                   (2022.48, "Jun 2022: new\nlegislature")):
        a.axvline(x, color="#666", lw=.7, ls=":")
        a.text(x, a.get_ylim()[1], lab, fontsize=6, va="top", ha="right", rotation=90, color="#444")
    a.axhline(0, color="#999", lw=.5)
    a.set_ylabel("z (Assemblee's own speech-level SD)")
    a.xaxis.set_major_locator(FT.MaxNLocator(integer=True, nbins=6))
    a.set_title("(a) Assemblee: flat 2007-2021, a step in 2022-23", fontsize=8.5)
    a.legend(fontsize=6.5, loc="lower left")
    # (b) Assemblee slope by era handling x window
    a = fig.add_subplot(gs[0, 1])
    s = res[(res.check == "Assemblee era handling") & (res.outcome == "A")]
    keys = s[["window", "controls"]].drop_duplicates().to_numpy().tolist()
    for i, (w, c) in enumerate(keys):
        for off, (ver, col, mk) in zip((-.22, 0, .22), (("T0", FT.COLOR["assemblee"], "o"), ("T1", "#222", "s"),
                                                         ("T4c x", "#E69F00", "D"))):
            r = s[(s.window == w) & (s.controls == c) & (s.version == ver)]
            if len(r):
                r = r.iloc[0]
                a.errorbar(r.slope_sd, i + off, xerr=[[r.slope_sd - r.sd_lo], [r.sd_hi - r.slope_sd]], fmt=mk, ms=3.5,
                           color=col, lw=.9, label=ver if i == 0 else None)
    a.set_yticks(range(len(keys)))
    a.set_yticklabels([f"{w} | {c}" for w, c in keys], fontsize=6.5)
    a.invert_yaxis()
    a.axvline(0, color="#444", lw=.8)
    a.set_xlabel("arousal slope, SD per decade (95% CI clustered by year); controls: length + topic + coverage + ...")
    a.set_title("(b) Assemblee arousal trend: depends on how the transcript-format breaks are handled", fontsize=8.5)
    a.legend(fontsize=7, loc="lower right")
    # (c) Assemblee monthly series after mid-2013 (no era terms) + break scan
    a = fig.add_subplot(gs[1, 0])
    mo = ex["monthly"]
    for ver, col in (("T0", FT.COLOR["assemblee"]), ("T4c x", "#E69F00")):
        q = mo[(mo.version == ver) & (mo.outcome == "A") & (mo.year >= 2017)].sort_values(["year", "month"])
        x = q.year + (q.month - .5) / 12
        a.plot(x, q.z_adj_no_era, ".", ms=2.5, color=col, alpha=.5)
        a.plot(x, q.z_adj_no_era.rolling(6, min_periods=4, center=True).mean(), "-", color=col, lw=1.4,
               label=f"{ver} arousal, 6-month rolling")
    for x in (2021.0, 2022.42):
        a.axvline(x, color="#666", lw=.7, ls=":")
    br = ex["breaks"]
    best = br[(br.kind == "scan") & (br.version == "T0") & (br.outcome == "A")].sort_values("sse").iloc[0]
    a.set_title(f"(c) Assemblee monthly (length/topic/coverage-adjusted, no era terms)\n"
                f"best single step after mid-2013 (T0): {int(best.break_year)}-{int(best.break_month):02d}, "
                f"{best.step_sd:+.2f} SD", fontsize=8)
    a.legend(fontsize=6.5, loc="upper left")
    a.set_ylabel("z")
    # (d) US / UK / all rows
    a = fig.add_subplot(gs[1, 1])
    picks = []
    for p in FT.PARL4:
        for samp in ("substantive", "all rows (+row-type dummies)"):
            picks.append((p, "main model, three scores", "full span", samp, None))
    picks += [("us_congress", "US speaker names", "full span", "substantive within-speaker", None),
              ("uk_commons", "UK split", "1988-2009", "substantive", None),
              ("uk_commons", "UK split", "2010-2019", "substantive", None)]
    k, yt_, yl = 0, [], []
    for p, chk, w, samp, _ in picks:
        for axn in ("A", "V"):
            if chk == "main model, three scores" and samp.startswith("all") and axn == "V":
                continue
            for off, (ver, mk) in zip((-.22, 0, .22), (("T0", "o"), ("T1", "s"), ("T4c x", "D"))):
                r = res[(res.source == p) & (res.check == chk) & (res.window == w) & (res["sample"] == samp)
                        & (res.version == ver) & (res.outcome == axn)]
                if len(r):
                    r = r.iloc[0]
                    a.errorbar(r.slope_sd, k + off, xerr=[[r.slope_sd - r.sd_lo], [r.sd_hi - r.slope_sd]], fmt=mk,
                               ms=3.2, lw=.9, color=FT.COLOR[p], mfc="white" if ver == "T0" else None)
            yt_.append(k)
            yl.append(f"{FT.PARL_LABEL[p]} {'arousal' if axn == 'A' else 'valence'} | {w} | {samp}")
            k += 1
        k += .3
    a.set_yticks(yt_)
    a.set_yticklabels(yl, fontsize=6.2)
    a.invert_yaxis()
    a.axvline(0, color="#444", lw=.8)
    a.set_xlabel("slope, SD per decade (95% CI clustered by year); markers: o T0, s T1, D T4c x (names and stage "
                 "directions removed)")
    a.set_title("(d) Substantive vs all rows; US names removed / within speaker; UK before and after 2010", fontsize=8.5)
    fig.suptitle("F9  Sensitivity checks: era handling, speech filter, speaker names, UK split", fontweight="bold",
                 fontsize=10)
    FT.stamp(fig, "  T4c x = our T4c unshrunk mean (US names, notes and French stage directions removed; tails "
                  "x2; sentence weights).")
    fig.savefig(os.path.join(FT.FIG, "F9_full_sensitivity.png"), bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    t0 = time.time()
    out, ex = [], {}
    for p in FT.PARL4:
        analyse(p, out, ex)
    res = pd.DataFrame(out)
    FT.dump(res, "F9_full_sensitivity", "sensitivity checks: slope per decade, year-clustered 95% CI; slope_sd in the "
            "parliament's substantive-row SD; T4c x = our T4c unshrunk mean")
    FT.dump(ex["breaks"], "F9_full_assemblee_breaks", "Assemblee monthly series after Jun 2013 (no era terms): one-break "
            "scan (level step + linear trend) and the two candidate steps (Jan 2021, Jun 2022), HAC(6) CIs")
    FT.dump(ex["years"], "F9_full_assemblee_years", "Assemblee raw yearly means, z on own scale, T0 / T1 / T4c x")
    FT.dump(ex["monthly"], "F9_full_assemblee_monthly", "Assemblee monthly means, length/topic/coverage-adjusted, no era terms")
    leg = legislature_share()
    FT.dump(leg, "F9_full_legislature_share", "Algan-style share per Assemblee legislature (row-weighted yearly shares)")
    figure(res, ex)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 500)
    print(res[["source", "check", "version", "outcome", "window", "sample", "controls", "slope_sd", "sd_lo", "sd_hi",
               "G", "N"]].round(3).to_string())
    br = ex["breaks"]
    print(br[br.kind != "scan"].round(3).to_string())
    sc = br[br.kind == "scan"]
    print(sc.loc[sc.groupby(["version", "outcome"]).sse.idxmin()].round(3).to_string())
    print(leg.round(3).to_string())
    print(f"done in {time.time() - t0:.0f}s")
