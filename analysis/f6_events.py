"""F6 events: did emotion move around the 2008 crisis, the 2015 migration peak, Covid (March 2020) and the
ChatGPT release (Nov 2022)?  Hi!ckathon #7, group38.

Series: monthly means of substantive rows (>= 20 words, not procedural), per parliament, after removing (pooled, no
time terms) the effects of length bin, the 10 topic flags and the transcript-format era, so that a change in the mix of
long/short or topical rows in a month does not look like an event.  Months with < 30 rows are dropped.

Two statistics per parliament x event x score, in the parliament's speech-level SD:
  * d12  = mean of the 12 months from the event month minus mean of the 12 months before;
  * its  = interrupted time series in +/- 24 months: level change at the event net of the pre-event slope
           (segmented OLS y = a + b t + c post + d t post, Newey-West SE with 3 lags) -> c.
Honest uncertainty: **placebo dates**.  Both statistics are recomputed at every month whose window fits in the data and
lies > 12 months from all four events; the share of placebo |d12| >= |observed| is the empirical p-value (it absorbs
autocorrelation, agenda seasons and slow drifts that a textbook SE misses).
Negative-control series (should not react to events unless transcription changed): share of rows with "!", mean
log length, share of procedural rows (all rows).
Multiple comparisons: 4 parliaments x 4 events x 4 score series = 64 d12 tests and 60 ITS
tests (some windows lack 24 months); T0 and T1 are near-duplicates, so there are roughly half as many independent tests.
Report both statistics.  **US new-Congress check:** the strongest ITS signal (US valence, Dec 2022) sits one month
before the 118th Congress (Jan 2023); both statistics are also computed at every new Congress (January of odd years,
1997-2023) against the same placebo dates -> ``F6_full_us_new_congress``.
Run: python analysis/f6_events.py   (~1 min, < 1 GB)
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from full_trends import ART, COLOR, FIG, LEN_EDGES, LEN_LABELS, PARL, PARL_LABEL, THL, dump, stamp  # noqa: E402

EVENTS = {"2008 crisis (Lehman, Sep 2008)": "2008-09", "2015 migration peak (Sep 2015)": "2015-09",
          "Covid (Mar 2020)": "2020-03", "ChatGPT release (Nov 30, 2022)": "2022-12"}
SCORES = {"T0 arousal": "T0_A", "T1 arousal": "T1_A_nocue", "T0 valence": "T0_V", "T1 valence": "T1_V"}  # T1 A = a_nocue
CONTROLS_NEG = {"share with '!'": "exclamation_present", "mean log length": "log_n_words",
                "share procedural": "procedural"}
MIN_N = 30


def mindex(ym: str) -> int:
    y, m = ym.split("-")
    return int(y) * 12 + int(m) - 1


def load(parl: str) -> pd.DataFrame:
    f = os.path.join(ART, "frame_italy.parquet" if parl == "italy" else "frame_full.parquet")
    cols = ["source", "year", "month", "row_type", "n_words", "n_hits", "format_era", "exclamation_present",
            "log_n_words", "procedural", *THL, *SCORES.values()]
    d = (pl.scan_parquet(f).filter((pl.col("source") == parl) & (pl.col("n_hits") >= 1) & ~pl.col("video_only")
                                   & pl.col("month").is_not_null()).select(cols).collect().to_pandas())
    frac = float(os.environ.get("HK38_DEBUG_FRAC", "1"))          # < 1 only for quick debugging runs
    if frac < 1:
        d = d.sample(frac=frac, random_state=38).reset_index(drop=True)
    d["t"] = d["year"].astype(int) * 12 + d["month"].astype(int) - 1
    d["len_bin"] = pd.cut(d["n_words"].clip(lower=1), LEN_EDGES, right=False, labels=LEN_LABELS).astype(str)
    return d


def monthly(d: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Adjusted monthly means of the scores (substantive rows) + raw monthly negative-control series (all rows)."""
    s = d[d.row_type == "substantive"].copy()
    Z = pd.get_dummies(s[["len_bin"]].astype(str), drop_first=True).astype(float)
    Z = pd.concat([Z, s[THL].astype(float), pd.get_dummies(s.format_era.astype(str), prefix="era", drop_first=True).astype(float)], axis=1)
    Z = sm.add_constant(Z.to_numpy(float))
    sds = {}
    for name, col in SCORES.items():
        y = s[col].to_numpy(float)
        beta = np.linalg.lstsq(Z, y, rcond=None)[0]
        s[f"adj_{col}"] = y - Z[:, 1:] @ beta[1:]            # remove mix effects, keep the level
        sds[col] = y.std()
    g = s.groupby("t")
    mm = g[[f"adj_{c}" for c in SCORES.values()]].mean()
    mm["n"] = g.size()
    mm = mm[mm.n >= MIN_N]
    ga = d.groupby("t")
    neg = ga[list(CONTROLS_NEG.values())].mean().astype(float)
    neg["n_all"] = ga.size()
    out = mm.join(neg, how="left")
    return out, sds


def stats_at(series: pd.Series, t0: int) -> tuple[float, float, float] | None:
    """d12 and ITS level change at month t0 (None if the window is too sparse)."""
    pre = series[(series.index >= t0 - 12) & (series.index < t0)]
    post = series[(series.index >= t0) & (series.index < t0 + 12)]
    if len(pre) < 8 or len(post) < 8:
        return None
    d12 = post.mean() - pre.mean()
    w = series[(series.index >= t0 - 24) & (series.index < t0 + 24)]
    if (w.index < t0).sum() < 14 or (w.index >= t0).sum() < 14:
        return d12, np.nan, np.nan
    tt = (w.index.to_numpy() - t0).astype(float)
    post_i = (tt >= 0).astype(float)
    X = sm.add_constant(np.column_stack([tt, post_i, tt * post_i]))
    r = sm.OLS(w.to_numpy(float), X).fit(cov_type="HAC", cov_kwds={"maxlags": 3})
    return d12, float(r.params[2]), float(r.bse[2])


def analyse() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, series_rows, congress_rows = [], [], []
    ev_t = {k: mindex(v) for k, v in EVENTS.items()}
    for p in PARL:
        d = load(p)
        mm, sds = monthly(d)
        for t, r in mm.iterrows():
            series_rows.append(dict(source=p, year=t // 12, month=t % 12 + 1, n=int(r.n),
                                    **{f"{k}_z": (r[f"adj_{c}"] - mm[f"adj_{c}"].mean()) / sds[c] for k, c in SCORES.items()},
                                    **{k: r[c] for k, c in CONTROLS_NEG.items()}))
        allseries = {k: mm[f"adj_{c}"] / sds[c] for k, c in SCORES.items()}
        allseries.update({k: mm[c] for k, c in CONTROLS_NEG.items()})
        tmin, tmax = mm.index.min(), mm.index.max()
        placebo_t = [t for t in range(tmin + 12, tmax - 11) if all(abs(t - e) > 12 for e in ev_t.values())]
        for name, ser in allseries.items():
            pl_d12, pl_its = [], []
            for t in placebo_t:
                s_ = stats_at(ser, t)
                if s_ is not None:
                    pl_d12.append(s_[0])
                    pl_its.append(s_[1])
            pl_d12, pl_its = np.array(pl_d12), np.array(pl_its)
            for ev, t0 in ev_t.items():
                s_ = stats_at(ser, t0)
                if s_ is None:
                    rows.append(dict(source=p, event=ev, series=name, available=False))
                    continue
                d12, its, its_se = s_
                its_ok = pl_its[~np.isnan(pl_its)]
                rows.append(dict(source=p, event=ev, series=name, available=True, d12=d12,
                                 placebo_p_d12=float((np.abs(pl_d12) >= abs(d12)).mean()) if len(pl_d12) else np.nan,
                                 placebo_lo=float(np.percentile(pl_d12, 2.5)) if len(pl_d12) else np.nan,
                                 placebo_hi=float(np.percentile(pl_d12, 97.5)) if len(pl_d12) else np.nan,
                                 its_level=its, its_lo=its - 1.96 * its_se, its_hi=its + 1.96 * its_se,
                                 placebo_p_its=float((np.abs(its_ok) >= abs(its)).mean()) if len(its_ok) and not np.isnan(its) else np.nan,
                                 n_placebo=len(pl_d12),
                                 n_months_pre=int(((ser.index >= t0 - 12) & (ser.index < t0)).sum()),
                                 n_months_post=int(((ser.index >= t0) & (ser.index < t0 + 12)).sum())))
            if p == "us_congress" and name in SCORES:                # new Congress = January of odd years
                for y in range(1997, 2025, 2):
                    s_ = stats_at(ser, mindex(f"{y}-01"))
                    if s_ is None or np.isnan(s_[1]):
                        continue
                    congress_rows.append(dict(source=p, congress_start=f"{y}-01", series=name, d12=s_[0],
                                              placebo_p_d12=float((np.abs(pl_d12) >= abs(s_[0])).mean()),
                                              its_level=s_[1],
                                              placebo_p_its=float((np.abs(pl_its[~np.isnan(pl_its)]) >= abs(s_[1])).mean())))
        print(p, "months:", len(mm), "placebo dates:", len(placebo_t), flush=True)
    return pd.DataFrame(rows), pd.DataFrame(series_rows), pd.DataFrame(congress_rows)


def figure(res: pd.DataFrame, ser: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(17, 6.2), gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for a, kind in zip(axs[:2], ("arousal", "valence")):
        k, yt, yl = 0, [], []
        for ev in EVENTS:
            for p in PARL:
                sub = res[(res.source == p) & (res.event == ev) & res.available.astype(bool)]
                if not len(sub):
                    continue
                for ver, off, mfc in (("T0", 0, "white"), ("T1", .25, None)):
                    r = sub[sub.series == f"{ver} {kind}"]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    a.plot([r.placebo_lo, r.placebo_hi], [k + off, k + off], color="#dddddd", lw=5, solid_capstyle="butt")
                    a.plot(r.d12, k + off, "o", ms=4.5, color=COLOR[p], mfc=mfc)
                    if not np.isnan(r.its_level):
                        a.plot(r.its_level, k + off, "x", ms=4, color=COLOR[p], mew=1)
                    if r.placebo_p_d12 < 0.05:
                        a.text(r.d12, k + off - .25, f"p={r.placebo_p_d12:.2f}", fontsize=5.5, ha="center")
                    if r.placebo_p_its < 0.05:
                        a.text(r.its_level, k + off + .45, f"ITS p={r.placebo_p_its:.3f}", fontsize=5.5, ha="center",
                               color="#a00")
                yt.append(k + .12)
                yl.append(f"{ev.split(' (')[0]} | {PARL_LABEL[p]}")
                k += 1
            k += .6
        a.axvline(0, color="#444", lw=.8)
        a.set_yticks(yt)
        a.set_yticklabels(yl, fontsize=6.5)
        a.invert_yaxis()
        a.set_xlabel("SD; dot = d12 (12 months after - before),\nx = ITS level change, grey = 95% of placebo d12", fontsize=7.5)
        a.set_title(f"{kind.capitalize()}: change at the event vs ordinary swings\n(open = T0, filled = T1; "
                    "placebo p shown when < 0.05; 64 d12 + 60 ITS tests in all)", fontsize=8.5)
    a = axs[2]
    for p in PARL:
        s = ser[ser.source == p].copy()
        s["x"] = s.year + (s.month - .5) / 12
        s = s.sort_values("x")
        a.plot(s.x, s["T1 arousal_z"].rolling(12, min_periods=8, center=True).mean(), color=COLOR[p], lw=1.2,
               label=PARL_LABEL[p])
    for ev, ym in EVENTS.items():
        x = int(ym[:4]) + (int(ym[5:]) - .5) / 12
        a.axvline(x, color="#444", lw=.6, ls=":")
        a.text(x, a.get_ylim()[1], ev.split(" (")[0], rotation=90, fontsize=6, va="top", ha="right")
    a.set_ylabel("T1 arousal, monthly, adjusted, 12-month rolling mean (SD)")
    a.legend(fontsize=6.5, loc="lower left")
    a.set_title("Monthly series (substantive rows, mix-adjusted)", fontsize=8.5)
    fig.suptitle("F6  Events: does emotion jump at the 2008 crisis, 2015 migration peak, Covid and ChatGPT?",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .95))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F6_full_events.png"))
    plt.close(fig)


if __name__ == "__main__":
    res, ser, cong = analyse()
    dump(cong, "F6_full_us_new_congress", "US: d12 and ITS level at each new Congress (January of odd years), placebo p "
         "vs the same non-event months as F6_full_events")
    dump(res, "F6_full_events", "d12 = 12 months after minus 12 before (SD); placebo p = share of non-event months with |d12| >= observed")
    dump(ser, "F6_full_monthly_series", "monthly mix-adjusted means of substantive rows, z on the parliament's own scale")
    figure(res, ser)
    pd.set_option("display.width", 250)
    print(res[res.available.astype(bool)][["source", "event", "series", "d12", "placebo_p_d12", "placebo_lo", "placebo_hi",
                                           "its_level", "its_lo", "its_hi", "placebo_p_its", "n_placebo"]].round(3).to_string())
    sc = res[res.available.astype(bool) & res.series.isin(list(SCORES))]
    print("d12 tests:", int(sc.d12.notna().sum()), "placebo p < .05:", int((sc.placebo_p_d12 < .05).sum()),
          "| ITS tests:", int(sc.placebo_p_its.notna().sum()), "placebo p < .05:", int((sc.placebo_p_its < .05).sum()))
    print(cong.round(3).to_string())
