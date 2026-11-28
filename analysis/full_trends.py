"""Task 2, full data: trends (F1), shift-share (F2), Gelbach (F2b), themes (F4), specification curve (F7).

Hi!ckathon #7, group38.  Reads the frames made by ``analysis/build_full.py`` (train + test = 1,242,708
speeches; Italy 438,394 separately).  T0 and T1 are run side by side; score versions are a parameter (``VERSIONS``,
``SPEC_OUTCOMES``): a new score needs a line there (its columns must be in the frame, see build_full.SCORES).

Inference: every slope uses year-clustered (CR1) standard errors with t(G-1) critical values (G = number of years),
because a trend is identified from between-year variation; bootstrap CIs resample whole years.  See ``analysis/xp.py``.

Base sample: speeches with >= 1 NRC lexicon word, Assemblee "video only" placeholders removed.
Run:  python analysis/full_trends.py        (~3-6 min, < 2.5 GB)
"""
from __future__ import annotations

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import polars as pl
from scipy import stats as st

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import themes as T  # noqa: E402
import xp  # noqa: E402
from paths import FRAMES as ART, ROOT  # noqa: E402

FIG = os.environ.get("HK38_FIG", os.path.join(ROOT, "figures"))
DATA_DIR = os.path.join(FIG, "data")
os.makedirs(DATA_DIR, exist_ok=True)

# ---------------------------------------------------------------------------------------------- parameters
# Task 2 uses T0 and T1 with arousal WITHOUT cue points (`a_nocue`), because T1's "!" / stage-direction points follow
# transcript conventions (French "!", Assemblee 2013 format change).
VERSIONS = {"T0": {"A": "T0_A", "V": "T0_V"}, "T1": {"A": "T1_A_nocue", "V": "T1_V"}}
SPEC_OUTCOMES = {("T0", "A"): "T0_A", ("T0", "V"): "T0_V", ("T1", "A"): "T1_A_nocue", ("T1", "V"): "T1_V",
                 ("T1 with cue points", "A"): "T1_A", ("T1 no shrink", "A"): "T1_A_noshrink",
                 ("T1 no shrink", "V"): "T1_V_noshrink", ("T1 neutral prior", "A"): "T1_A_neutral",
                 ("T1 neutral prior", "V"): "T1_V_neutral"}
YCOLS = list(dict.fromkeys(SPEC_OUTCOMES.values()))
PARL = ["assemblee", "senat", "uk_commons", "us_congress", "italy"]
PARL4 = PARL[:4]
PARL_LABEL = {"assemblee": "Assemblee (FR)", "senat": "Senat (FR)", "uk_commons": "Commons (UK)",
              "us_congress": "Congress (US)", "italy": "Italy (IT)*"}
COLOR = {"assemblee": "#0072B2", "senat": "#009E73", "uk_commons": "#D55E00", "us_congress": "#CC79A7",
         "italy": "#8C6D1F"}
EVENTS = [(2008.7, "2008 crisis"), (2015.7, "2015 migration"), (2020.2, "Covid"), (2022.9, "ChatGPT")]
LEN_EDGES = [0, 10, 30, 100, 300, 1e9]
LEN_LABELS = ["1-9 words", "10-29", "30-99", "100-299", "300+"]
THL = [f"th{i:02d}" for i in range(1, 11)]
THS = [f"st{i:02d}" for i in range(1, 11)]
LEN, SPL, COV, HITS = ["lb1", "lb2", "lb3", "lb4"], ["lw", "lw2"], ["cov"], ["lhits"]
ERA = ["era2", "era3"]                      # transcript-format eras (Assemblee 2013 / 2021; Italy 2013 / 2018)
RT = ["rt_inter", "rt_short", "rt_subst"]   # row type dummies (reference = procedural formula)
XN = ["const", "dec", *LEN, *SPL, *THL, *THS, *COV, *HITS, *ERA, *RT]
MODELS = {"M0 raw": [], "M1 +length": LEN, "M2 +length+topic": LEN + THL, "M3 +length+topic+coverage": LEN + THL + COV,
          "M4 +length+topic+coverage+format era": LEN + THL + COV + ERA}
MAIN = "M4 +length+topic+coverage+format era"   # = M3 where a parliament has a single format era
SPEC_CONTROLS = {"none": [], "length bins": LEN, "length spline": SPL, "length+topic": LEN + THL,
                 "length+topic(strict)": LEN + THS, "length+topic+coverage": LEN + THL + COV,
                 "length+topic(strict)+coverage": LEN + THS + COV, "length+topic+coverage+hits": LEN + THL + COV + HITS,
                 "length+topic+coverage+era": LEN + THL + COV + ERA,
                 "length+topic(strict)+coverage+era": LEN + THS + COV + ERA}
MAIN_SAMPLE = "substantive"
WINDOWS = {"full span": (1900, 2100), "2007-2019": (2007, 2019)}
N_BOOT = int(os.environ.get("HK38_NBOOT", "999"))
SEED = 38
STAMP = ("FULL DATA - train+test 1,242,708 rows (Italy 438,394 separately); main sample = substantive rows (>= 20 words, "
         "not procedural); T0 = NRC lexicon means, T1 = our theory-fixed lexicon score (arousal without cue points). No labels: describes the scores.")
plt.rcParams.update({"font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "figure.dpi": 130})


# ---------------------------------------------------------------------------------------------- data
def load(parl: str) -> pd.DataFrame:
    """All rows of one parliament with >= 1 NRC word (video placeholders removed), with length bins."""
    f = os.path.join(ART, "frame_italy.parquet" if parl == "italy" else "frame_full.parquet")
    cols = ["id", "split", "source", "year", "month", "n_words", "n_hits", "log_n_words", "nrc_hit_count_log",
            "nrc_word_coverage", "video_only", "procedural", "first_of_text", "text_repeats", "theme_primary",
            "theme_primary_strict", "row_type", "format_era", "speaker", *THL, *THS, *YCOLS]
    have = pl.scan_parquet(f).collect_schema().names()
    d = (pl.scan_parquet(f).filter((pl.col("source") == parl) & (pl.col("n_hits") >= 1) & ~pl.col("video_only")
                                   & pl.col("year").is_not_null())
         .select([c for c in cols if c in have]).collect().to_pandas())
    frac = float(os.environ.get("HK38_DEBUG_FRAC", "1"))          # < 1 only for quick debugging runs
    if frac < 1:
        d = d.sample(frac=frac, random_state=SEED).reset_index(drop=True)
    d["year"] = d["year"].astype(int)
    d["len_bin"] = pd.cut(d["n_words"].clip(lower=1), LEN_EDGES, right=False, labels=LEN_LABELS).astype(str)
    d["len3"] = d["len_bin"].map({"1-9 words": "short", "10-29": "short", "30-99": "mid", "100-299": "long", "300+": "long"})
    return d


def design(d: pd.DataFrame) -> np.ndarray:
    """Design matrix with every column any model may use (names = ``XN``)."""
    lb = d["len_bin"].to_numpy()
    lw = d["log_n_words"].to_numpy(np.float64) - 3.0
    era = d["format_era"].to_numpy()
    rt = d["row_type"].to_numpy()
    cols = [np.ones(len(d)), (d["year"].to_numpy() - 2007) / 10.0]
    cols += [(lb == b).astype(float) for b in LEN_LABELS[1:]]
    cols += [lw, lw ** 2]
    cols += [d[c].to_numpy(float) for c in THL + THS]
    cols += [d["nrc_word_coverage"].to_numpy(np.float64), d["nrc_hit_count_log"].to_numpy(np.float64)]
    cols += [(era == 2).astype(float), (era == 3).astype(float)]
    cols += [(rt == t).astype(float) for t in ("interjection", "short", "substantive")]
    return np.column_stack(cols)


def samples(d: pd.DataFrame) -> dict[str, np.ndarray]:
    """Sample definitions for the specification curve.  "substantive" (>= 20 words, not procedural) is the main one."""
    sub = (d["row_type"] == "substantive").to_numpy()
    f = {"substantive": sub, "substantive 30+ words": sub & (d["n_words"].to_numpy() >= 30),
         "substantive dedup texts": sub & d["first_of_text"].to_numpy(bool),
         "all rows (+row-type dummies)": np.ones(len(d), bool)}
    if (d["split"] == "train").any():
        f["substantive train only"] = sub & (d["split"] == "train").to_numpy()
        f["substantive test only"] = sub & (d["split"] == "test").to_numpy()
    if "speaker" in d and d["speaker"].notna().mean() > 0.5:
        f["substantive within-speaker"] = sub & d["speaker"].notna().to_numpy()
    return f


def within_speaker(X: np.ndarray, Y: np.ndarray, spk: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Speaker fixed effects by the within transformation (grand mean added back, so the constant stays 1)."""
    codes, inv = np.unique(spk, return_inverse=True)
    cnt = np.bincount(inv).astype(float)
    def dm(M):
        out = np.empty_like(M)
        for j in range(M.shape[1]):
            mj = np.bincount(inv, M[:, j]) / cnt
            out[:, j] = M[:, j] - mj[inv] + M[:, j].mean()
        return out
    return dm(X), dm(Y)


def dump(df: pd.DataFrame, name: str, note: str = "") -> None:
    """CSV + web-ready JSON (records) with the full-data stamp."""
    df.to_csv(os.path.join(DATA_DIR, f"{name}.csv"), index=False)
    with open(os.path.join(DATA_DIR, f"{name}.json"), "w") as fh:
        json.dump({"status": STAMP, "note": note, "name": name,
                   "rows": json.loads(df.to_json(orient="records", double_precision=6))}, fh)


def stamp(fig, extra: str = "") -> None:
    fig.text(0.01, 0.004, STAMP + extra, fontsize=6, color="#555", ha="left", va="bottom")


def _slope_row(r: dict, names: list[str], j: int, sdj: float) -> dict:
    jd = names.index("dec")
    b, s = r["beta"][jd, j], r["se"][jd, j]
    tcrit = st.t.ppf(0.975, r["df"])
    return dict(slope_per_decade=b, ci_lo=b - tcrit * s, ci_hi=b + tcrit * s,
                p=2 * st.t.sf(abs(b / s), r["df"]) if s > 0 else np.nan, slope_sd=b / sdj,
                sd_lo=(b - tcrit * s) / sdj, sd_hi=(b + tcrit * s) / sdj, G=r["G"], N=int(r["N"]))


# ---------------------------------------------------------------------------------------------- per parliament
def analyse_parliament(parl: str, rng: np.random.Generator) -> dict:
    """All regression-based outputs for one parliament: slopes, yearly means, Gelbach, spec curve, theme gaps/slopes."""
    d = load(parl)
    X, Y = design(d), d[YCOLS].to_numpy(np.float64)
    yrs = d["year"].to_numpy()
    sm = samples(d)
    sub = sm[MAIN_SAMPLE]
    out = {"slopes": [], "years": [], "gelbach": [], "spec": [], "theme_gap": [], "theme_slope": []}
    base = xp.YearXP(yrs[sub], X[sub], Y[sub], XN, YCOLS)
    sd, mu = base.total_sd(), base.total_mean()             # the parliament's own scale = substantive rows
    out["sd"] = {c: float(s) for c, s in zip(YCOLS, sd)}
    out["n"], out["n_sub"] = len(d), int(sub.sum())
    out["row_types"] = d["row_type"].value_counts().to_dict()
    era_cols = [c for c in base.usable(["const"] + ERA) if c != "const"]
    # ---- yearly means (raw + adjusted for length, topic, coverage, format era), z on the parliament's own scale
    am = base.adjusted_year_means([c for c in base.usable(["const"] + LEN + THL + COV) if c != "const"])
    if era_cols:
        # format-era steps are (almost) constant within a year, so year fixed effects cannot separate them; remove them
        # with the era coefficients of the main trend model M4 (linear trend + controls + era dummies)
        names4 = base.usable(["const", "dec"] + LEN + THL + COV + ERA)
        b4 = base.ols(names4, se=False)["beta"]
        for c in era_cols:
            j = base.xi[c]
            share_t = base.S[:, 0, j] / base.n
            share = base.S[:, 0, j].sum() / base.n.sum()
            am["adj"] = am["adj"] - np.outer(share_t - share, b4[names4.index(c)])
    for ver, ax_cols in VERSIONS.items():
        for axn, col in ax_cols.items():
            j = YCOLS.index(col)
            for g, yr in enumerate(am["years"]):
                out["years"].append(dict(source=parl, version=ver, outcome=axn, year=int(yr), n=int(am["n"][g]),
                                         raw_mean=am["raw"][g, j], raw_se=am["se"][g, j], adj_mean=am["adj"][g, j],
                                         z_raw=(am["raw"][g, j] - mu[j]) / sd[j], z_adj=(am["adj"][g, j] - mu[j]) / sd[j]))
    # ---- slopes: windows x samples x controls (spec curve); the main sample also gives the nested F1 models
    for wname, (lo, hi) in WINDOWS.items():
        wmask = (yrs >= lo) & (yrs <= hi)
        for sname, smask in sm.items():
            m = wmask & smask
            if len(np.unique(yrs[m])) < 5:
                continue
            Xm, Ym = X[m], Y[m]
            if sname == "substantive within-speaker":
                Xm, Ym = within_speaker(Xm, Ym, d["speaker"].to_numpy()[m])
            e = xp.YearXP(yrs[m], Xm, Ym, XN, YCOLS)
            ctrl_sets = {k: v for k, v in SPEC_CONTROLS.items() if not (k.endswith("+era") and not era_cols)}
            if sname == MAIN_SAMPLE:
                ctrl_sets.update(MODELS)
            for cname, ctrl in ctrl_sets.items():
                extra = RT if (sname.startswith("all rows") and cname != "none") else []
                names = e.usable(["const", "dec"] + ctrl + extra)
                r = e.ols(names)
                for (ver, axn), col in SPEC_OUTCOMES.items():
                    j = YCOLS.index(col)
                    row = dict(source=parl, version=ver, outcome=axn, window=wname, sample=sname, controls=cname,
                               **_slope_row(r, names, j, sd[j]), year_min=int(yrs[m].min()), year_max=int(yrs[m].max()))
                    if cname in SPEC_CONTROLS:
                        out["spec"].append(row)
                    if sname == MAIN_SAMPLE and cname in MODELS and ver in VERSIONS:
                        out["slopes"].append({**row, "model": cname})
            # ---- Gelbach: how much of the raw slope do length / topic / coverage / format era (/ row type) explain?
            if sname in (MAIN_SAMPLE, "all rows (+row-type dummies)"):
                groups = {"length": e.usable(LEN), "topic": e.usable(THL), "coverage": COV}
                if era_cols:
                    groups["format era"] = [c for c in e.usable(["const"] + ERA) if c != "const"]
                if sname.startswith("all rows"):
                    groups["row type"] = e.usable(RT)
                groups = {k: v for k, v in groups.items() if v}
                g0 = e.gelbach(["const", "dec"], groups, "dec")
                draws = [e.gelbach(["const", "dec"], groups, "dec", w) for w in e.boot_weights(N_BOOT, rng)]
                for ver, ax_cols in VERSIONS.items():
                    for axn, col in ax_cols.items():
                        j = YCOLS.index(col)
                        row = dict(source=parl, version=ver, outcome=axn, window=wname, sample=sname,
                                   G=len(e.years), N=int(e.n.sum()), sd=sd[j])
                        vals = {"raw_slope": (g0["base"][j], [dr["base"][j] for dr in draws]),
                                "adjusted_slope": (g0["full"][j], [dr["full"][j] for dr in draws])}
                        for gname in groups:
                            vals[f"explained_by_{gname}"] = (g0["contrib"][gname][j],
                                                             [dr["contrib"][gname][j] for dr in draws])
                        for k, (est, bs) in vals.items():
                            row[k] = est
                            row[f"{k}_lo"], row[f"{k}_hi"] = np.percentile(bs, [2.5, 97.5])
                        out["gelbach"].append(row)
    # ---- theme gaps (substantive rows): with vs without theme, year FE + length + other themes + format era
    ds, Xs, Ys, ys = d[sub], X[sub], Y[sub], yrs[sub]
    full = xp.YearXP(ys, Xs, Ys, XN, YCOLS)
    for tag, cols in (("loose", THL), ("strict", THS)):
        names = [c for c in full.usable(["const"] + LEN + cols + ERA) if c != "const"]
        r = full.fe_ols(names)
        for c in cols:
            if c not in names:
                continue
            k = names.index(c)
            for ver, ax_cols in VERSIONS.items():
                for axn, col in ax_cols.items():
                    j = YCOLS.index(col)
                    out["theme_gap"].append(dict(source=parl, tagging=tag, theme=c[2:], theme_label=T.THEME_SHORT[c[2:]],
                                                 version=ver, outcome=axn, n=int(ds[c].sum()), gap=r["est"][k, j],
                                                 ci_lo=r["lo"][k, j], ci_hi=r["hi"][k, j], gap_sd=r["est"][k, j] / sd[j],
                                                 sd_lo=r["lo"][k, j] / sd[j], sd_hi=r["hi"][k, j] / sd[j], p=r["p"][k, j]))
    # ---- theme slopes: within-theme trend (length + coverage + format era), and untagged rows
    subsets = {c[2:]: ds[c].to_numpy(bool) for c in THL}
    subsets["00"] = (ds["theme_primary"] == "00").to_numpy()
    for th, m in subsets.items():
        if m.sum() < 500 or len(np.unique(ys[m])) < 5:
            continue
        e = xp.YearXP(ys[m], Xs[m], Ys[m], XN, YCOLS)
        names = e.usable(["const", "dec"] + LEN + COV + ERA)
        r = e.ols(names)
        for ver, ax_cols in VERSIONS.items():
            for axn, col in ax_cols.items():
                j = YCOLS.index(col)
                out["theme_slope"].append(dict(source=parl, theme=th, theme_label=T.THEME_SHORT.get(th, "untagged"),
                                               version=ver, outcome=axn, n=int(m.sum()), **_slope_row(r, names, j, sd[j]),
                                               year_min=int(ys[m].min()), year_max=int(ys[m].max())))
    out["shift"] = shift_share(ds, d, parl, rng)
    out["theme_year"] = theme_year_table(ds, parl, mu, sd)
    return out


# ---------------------------------------------------------------------------------------------- F2 shift-share
def _ss(n1, s1, n2, s2):
    """Exact two-period shift-share on cell counts n (K,) and sums s (K, m): returns delta, composition, within (m,)."""
    w1, w2 = n1 / n1.sum(), n2 / n2.sum()
    with np.errstate(invalid="ignore", divide="ignore"):
        m1, m2 = s1 / n1[:, None], s2 / n2[:, None]
    m1 = np.where(np.isnan(m1), m2, m1)
    m2 = np.where(np.isnan(m2), m1, m2)
    m1, m2 = np.nan_to_num(m1), np.nan_to_num(m2)
    comp = ((w2 - w1)[:, None] * (m1 + m2) / 2).sum(axis=0)
    within = (((w1 + w2) / 2)[:, None] * (m2 - m1)).sum(axis=0)
    return comp + within, comp, within


def shift_share(ds: pd.DataFrame, d_all: pd.DataFrame, parl: str, rng: np.random.Generator) -> list[dict]:
    """Change between two periods = composition (mix of cells) + within-cell change.
    Substantive rows: topic / length / topic x length cells.  All rows: row-type cells (procedural, interjection,
    short, substantive): the mix of row types changes over time.  95% CIs: year (cluster) bootstrap."""
    ds = ds.assign(theme_len=ds["theme_primary"] + "|" + ds["len3"])
    cells = {"topic (primary, 11 cells)": ("theme_primary", ds), "topic strict (11 cells)": ("theme_primary_strict", ds),
             "length (5 bins)": ("len_bin", ds), "topic x length (33 cells)": ("theme_len", ds),
             "row type (4 cells, all rows)": ("row_type", d_all)}
    ycols = [c for v in VERSIONS.values() for c in v.values()]
    yrs_all = np.sort(ds["year"].unique())
    periods = {"2007-12 vs 2013-19": ((2007, 2012), (2013, 2019)),
               "first 6 vs last 6 years": ((yrs_all[0], yrs_all[0] + 5), (yrs_all[-1] - 5, yrs_all[-1]))}
    rows = []
    for cname, (ccol, d) in cells.items():
        g = d.groupby(["year", ccol])
        cnt = g.size().unstack(fill_value=0)
        sums = {c: g[c].sum().unstack(fill_value=0.0).reindex_like(cnt).fillna(0.0) for c in ycols}
        years = cnt.index.to_numpy()
        N = cnt.to_numpy(float)
        S = np.stack([sums[c].to_numpy(float) for c in ycols], axis=-1)       # (G, K, m)
        for pname, (p1, p2) in periods.items():
            i1 = np.where((years >= p1[0]) & (years <= p1[1]))[0]
            i2 = np.where((years >= p2[0]) & (years <= p2[1]))[0]
            if len(i1) < 3 or len(i2) < 3:
                continue
            est = _ss(N[i1].sum(0), S[i1].sum(0), N[i2].sum(0), S[i2].sum(0))
            bs = []
            for _ in range(N_BOOT):
                b1, b2 = rng.choice(i1, len(i1)), rng.choice(i2, len(i2))
                bs.append(np.stack(_ss(N[b1].sum(0), S[b1].sum(0), N[b2].sum(0), S[b2].sum(0))))
            bs = np.stack(bs)                                                    # (B, 3, m)
            lo, hi = np.percentile(bs, 2.5, axis=0), np.percentile(bs, 97.5, axis=0)
            for ver, ax_cols in VERSIONS.items():
                for axn, col in ax_cols.items():
                    j = ycols.index(col)
                    r = dict(source=parl, version=ver, outcome=axn, cells=cname, periods=pname,
                             p1=f"{p1[0]}-{p1[1]}", p2=f"{p2[0]}-{p2[1]}", n1=int(N[i1].sum()), n2=int(N[i2].sum()))
                    for k, nm in enumerate(("delta", "composition", "within")):
                        r[nm], r[f"{nm}_lo"], r[f"{nm}_hi"] = est[k][j], lo[k, j], hi[k, j]
                    rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------- F4 web table
def theme_year_table(d: pd.DataFrame, parl: str, mu: np.ndarray, sd: np.ndarray) -> list[dict]:
    """Theme x year rows for the website: n, raw mean and length-adjusted mean (pooled length-bin profile removed),
    plus z = length-adjusted mean on the parliament's own scale (mean 0, speech-level SD 1)."""
    ycols = [c for v in VERSIONS.values() for c in v.values()]
    adj = {}
    for c in ycols:
        prof = d.groupby("len_bin")[c].transform("mean")
        adj[c] = d[c] - (prof - d[c].mean())
    a = pd.DataFrame(adj)
    rows = []
    groups = {"all": np.ones(len(d), bool), "untagged": (d["theme_primary"] == "00").to_numpy()}
    for tag, cols in (("loose", THL), ("strict", THS)):
        gsets = dict(groups) if tag == "loose" else {}
        gsets.update({c[2:]: d[c].to_numpy(bool) for c in cols})
        for th, m in gsets.items():
            sub = d.loc[m, ["year"]].assign(**{f"{c}__raw": d.loc[m, c] for c in ycols},
                                            **{f"{c}__adj": a.loc[m, c] for c in ycols})
            g = sub.groupby("year")
            agg = g.mean()
            nn = g.size()
            for yr in agg.index:
                r = dict(source=parl, tagging=tag, theme=th, theme_label=T.THEME_SHORT.get(th, th), year=int(yr),
                         n=int(nn[yr]))
                for ver, ax_cols in VERSIONS.items():        # stable web names: <version>_<A|V>_* (T1_A = a_nocue)
                    for axn, c in ax_cols.items():
                        j = YCOLS.index(c)
                        r[f"{ver}_{axn}_mean"] = agg.loc[yr, f"{c}__raw"]
                        r[f"{ver}_{axn}_lenadj"] = agg.loc[yr, f"{c}__adj"]
                        r[f"{ver}_{axn}_z"] = (agg.loc[yr, f"{c}__adj"] - mu[j]) / sd[j]
                rows.append(r)
    return rows


# ---------------------------------------------------------------------------------------------- figures
def fig_f1(years: pd.DataFrame, slopes: pd.DataFrame) -> None:
    """F1: adjusted yearly means on each parliament's own z scale, T0 vs T1, with the M3 slopes in the titles."""
    fig, ax = plt.subplots(2, 5, figsize=(16, 6.4), sharex=False)
    for r, axn in enumerate(("A", "V")):
        for c, p in enumerate(PARL):
            a = ax[r, c]
            for ver, ls, col, lw in (("T0", "-", COLOR[p], 2.0), ("T1", "--", "#222222", 1.3)):
                g = years[(years.source == p) & (years.version == ver) & (years.outcome == axn) & (years.n >= 200)]
                if ver == "T0":
                    a.plot(g.year, g.z_raw, "o", ms=2.5, color="#aaaaaa", label="T0 raw mean")
                a.plot(g.year, g.z_adj, ls, color=col, lw=lw, label=f"{ver} adjusted (length, topic, coverage, format era)")
            for x, _ in EVENTS:
                a.axvline(x, color="#444", lw=.5, ls=":")
            a.axhline(0, color="#888", lw=.5)
            a.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=5))
            tt = []
            for ver in VERSIONS:
                s = slopes[(slopes.source == p) & (slopes.version == ver) & (slopes.outcome == axn)
                           & (slopes.window == "full span") & (slopes.model == MAIN)]
                if len(s):
                    s = s.iloc[0]
                    tt.append(f"{ver} {s.slope_sd:+.3f} [{s.sd_lo:+.3f},{s.sd_hi:+.3f}]")
            a.set_title(f"{PARL_LABEL[p]}\n" + "\n".join(tt), fontsize=7.5)
            if c == 0:
                a.set_ylabel(("Arousal" if axn == "A" else "Valence") + "\n(z, parliament's own speech-level SD)")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.03), frameon=False)
    for x, lab in EVENTS:
        ax[0, 4].text(x, ax[0, 4].get_ylim()[0], lab, rotation=90, fontsize=6, va="bottom", ha="right", color="#444")
    fig.suptitle("F1  Emotion by year (substantive speeches), adjusted for length, topic, lexicon coverage and transcript-"
                 "format era\n(titles: slope in SD per decade, 95% CI clustered by year)", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .95))
    stamp(fig, "  *Italy: translated-text caveat; years with n>=200 shown.")
    fig.savefig(os.path.join(FIG, "F1_full_emotion_by_year.png"))
    plt.close(fig)


def fig_f2(gel: pd.DataFrame, ss: pd.DataFrame) -> None:
    """F2: Gelbach (full span): raw slope, adjusted slope and the parts explained by length / topic / coverage."""
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.6))
    parts = [("raw_slope", "raw slope", "#333333"), ("adjusted_slope", "slope after controls", "#0072B2"),
             ("explained_by_length", "explained by length", "#E69F00"),
             ("explained_by_topic", "explained by topic", "#009E73"),
             ("explained_by_coverage", "explained by lexicon coverage", "#CC79A7"),
             ("explained_by_format era", "explained by transcript-format era", "#56B4E9")]
    seen = set()
    for a, axn in zip(axs, ("A", "V")):
        k, yt, yl = 0, [], []
        for p in PARL:
            for ver in VERSIONS:
                r = gel[(gel.source == p) & (gel.version == ver) & (gel.outcome == axn) & (gel.window == "full span")
                        & (gel["sample"] == MAIN_SAMPLE)]
                if not len(r):
                    continue
                r = r.iloc[0]
                for off, (key, lab, col) in enumerate(parts):
                    if key not in r or pd.isna(r[key]):
                        continue
                    y = k + off * 0.15
                    est, lo, hi = r[key] / r.sd, r[f"{key}_lo"] / r.sd, r[f"{key}_hi"] / r.sd
                    a.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt="o", ms=3.5, color=col, lw=1,
                               label=lab if lab not in seen else None)
                    seen.add(lab)
                yt.append(k + 0.3)
                yl.append(f"{PARL_LABEL[p]}  {ver}")
                k += 1
            k += 0.5
        a.axvline(0, color="#444", lw=.8)
        a.set_yticks(yt)
        a.set_yticklabels(yl, fontsize=7)
        a.invert_yaxis()
        a.set_xlabel("SD per decade (95% CI, year (cluster) bootstrap)")
        a.set_title(("Arousal" if axn == "A" else "Valence") + ": how much of the trend is length / topic / coverage / format era?")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, fontsize=8, bbox_to_anchor=(0.5, 0.03), frameon=False)
    fig.suptitle("F2  Gelbach decomposition of the full-span trend (raw slope = slope after controls + explained parts)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .08, 1, .95))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F2_full_gelbach.png"))
    plt.close(fig)
    # shift-share companion figure
    sub = ss[(ss.cells == "topic x length (33 cells)")]
    fig, axs = plt.subplots(1, 2, figsize=(14, 5.2))
    for a, axn in zip(axs, ("A", "V")):
        k, yt, yl = 0, [], []
        for pername in ("2007-12 vs 2013-19", "first 6 vs last 6 years"):
            for p in PARL:
                for ver in VERSIONS:
                    r = sub[(sub.source == p) & (sub.version == ver) & (sub.outcome == axn) & (sub.periods == pername)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    sdv = gel[(gel.source == p) & (gel.version == ver) & (gel.outcome == axn)].sd.iloc[0]
                    for off, (key, col, lab) in enumerate((("delta", "#333333", "total change"),
                                                           ("composition", "#E69F00", "composition (topic x length mix)"),
                                                           ("within", COLOR[p], "within-cell change"))):
                        est, lo, hi = r[key] / sdv, r[f"{key}_lo"] / sdv, r[f"{key}_hi"] / sdv
                        a.errorbar(est, k + off * .22, xerr=[[est - lo], [hi - est]], fmt="o", ms=3.5, color=col, lw=1,
                                   label=lab if (k == 0) else None)
                    yt.append(k + .22)
                    yl.append(f"{pername[:10]} {PARL_LABEL[p]} {ver} ({r.p1}->{r.p2})")
                    k += 1
                k += .3
            k += .8
        a.axvline(0, color="#444", lw=.8)
        a.set_yticks(yt)
        a.set_yticklabels(yl, fontsize=6)
        a.invert_yaxis()
        a.set_xlabel("change in SD units (95% CI, year (cluster) bootstrap)")
        a.set_title(("Arousal" if axn == "A" else "Valence") + ": shift-share, topic x length cells")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.02), frameon=False)
    fig.suptitle("F2b  Change between periods = change in the topic/length mix + change within topic/length cells",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .07, 1, .95))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F2b_full_shift_share.png"))
    plt.close(fig)


def fig_f4(gap: pd.DataFrame, tsl: pd.DataFrame, slopes: pd.DataFrame) -> None:
    """F4: (a) theme gaps heat map (T1 colour, 'T1 / T0' text); (b) within-theme slopes vs parliament slope."""
    labels = [T.THEME_SHORT[f"{i:02d}"] for i in range(1, 11)]
    fig, axs = plt.subplots(1, 2, figsize=(15, 5.4))
    for a, axn in zip(axs, ("A", "V")):
        g = gap[(gap.tagging == "loose") & (gap.outcome == axn)]
        m1 = g[g.version == "T1"].pivot(index="theme_label", columns="source", values="gap_sd").reindex(labels)[PARL]
        m0 = g[g.version == "T0"].pivot(index="theme_label", columns="source", values="gap_sd").reindex(labels)[PARL]
        sig = (g.assign(s=np.sign(g.sd_lo) == np.sign(g.sd_hi)).pivot_table(index="theme_label", columns="source",
                                                                              values="s", aggfunc="all")
               .reindex(labels)[PARL])
        lim = np.nanmax(np.abs(m1.to_numpy()))
        im = a.imshow(m1.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        for i in range(10):
            for j in range(5):
                v1, v0 = m1.iloc[i, j], m0.iloc[i, j]
                if np.isnan(v1):
                    continue
                a.text(j, i, f"{v1:+.2f} / {v0:+.2f}" + ("" if sig.iloc[i, j] else "\n(ns)"), ha="center", va="center",
                       fontsize=6.5, color="white" if abs(v1) > .6 * lim else "#222")
        a.set_xticks(range(5))
        a.set_xticklabels([PARL_LABEL[p] for p in PARL], fontsize=7.5)
        a.set_yticks(range(10))
        a.set_yticklabels(labels, fontsize=7.5)
        a.grid(False)
        fig.colorbar(im, ax=a, label="gap in SD (T1); text = T1 / T0", shrink=.8)
        a.set_title(("Arousal" if axn == "A" else "Valence") + ": speeches with the theme vs without\n"
                    "(year FE + length bins + other themes; ns = a CI includes 0)", fontsize=8.5)
    fig.suptitle("F4  Which topics sound more emotional?  (multi-label dictionary tags, full data)", fontweight="bold")
    fig.tight_layout(rect=(0, .03, 1, .95))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F4_full_theme_gaps.png"))
    plt.close(fig)
    # within-theme slopes
    fig, axs = plt.subplots(2, 5, figsize=(17, 7.5), sharey=True)
    order = [f"{i:02d}" for i in range(1, 11)] + ["00"]
    for r, axn in enumerate(("A", "V")):
        for c, p in enumerate(PARL):
            a = axs[r, c]
            for off, ver, mk in ((-.15, "T0", "o"), (.15, "T1", "s")):
                s = tsl[(tsl.source == p) & (tsl.outcome == axn) & (tsl.version == ver)].set_index("theme").reindex(order)
                y = np.arange(len(order)) + off
                a.errorbar(s.slope_sd, y, xerr=[s.slope_sd - s.sd_lo, s.sd_hi - s.slope_sd], fmt=mk, ms=3,
                           color=COLOR[p] if ver == "T0" else "#222", lw=.8, label=ver, mfc="white" if ver == "T0" else None)
                ov = slopes[(slopes.source == p) & (slopes.version == ver) & (slopes.outcome == axn)
                            & (slopes.window == "full span") & (slopes.model == MAIN)]
                if len(ov):
                    a.axvline(ov.slope_sd.iloc[0], color=COLOR[p] if ver == "T0" else "#222", lw=.8,
                              ls="-" if ver == "T0" else "--")
            a.axvline(0, color="#999", lw=.6)
            a.set_yticks(range(len(order)))
            a.set_yticklabels([T.THEME_SHORT.get(t, "untagged") for t in order], fontsize=7)
            a.invert_yaxis() if c == 0 and r == 0 else None
            a.set_title(f"{PARL_LABEL[p]} - {'arousal' if axn == 'A' else 'valence'}", fontsize=8)
            if r == 1:
                a.set_xlabel("within-theme slope, SD per decade")
    axs[0, 0].legend(fontsize=7)
    fig.suptitle("F4b  Where does emotion rise?  Trend inside each theme (length + coverage controls; lines = whole "
                 "parliament, M3)", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .95))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F4b_full_theme_slopes.png"))
    plt.close(fig)


def fig_f7(spec: pd.DataFrame) -> None:
    """F7: specification curve, every slope (SD/decade) under every score version x controls x sample x window."""
    fig = plt.figure(figsize=(17, 8.5))
    gs = fig.add_gridspec(3, 5, height_ratios=[2.2, 2.2, 1.6], hspace=.45, wspace=.25)
    summary = []
    for c, p in enumerate(PARL):
        for r, axn in enumerate(("A", "V")):
            a = fig.add_subplot(gs[r, c])
            s = spec[(spec.source == p) & (spec.outcome == axn)].sort_values("slope_sd").reset_index(drop=True)
            x = np.arange(len(s))
            pos = s.sd_lo > 0
            neg = s.sd_hi < 0
            col = np.where(pos, "#D55E00", np.where(neg, "#0072B2", "#999999"))
            a.vlines(x, s.sd_lo, s.sd_hi, color=col, lw=.6, alpha=.6)
            a.scatter(x, s.slope_sd, s=3, c=col)
            mc = "length+topic+coverage+era" if (s.controls == "length+topic+coverage+era").any() else "length+topic+coverage"
            main = s[(s.version == "T1") & (s.controls == mc) & (s["sample"] == MAIN_SAMPLE) & (s.window == "full span")]
            main0 = s[(s.version == "T0") & (s.controls == mc) & (s["sample"] == MAIN_SAMPLE) & (s.window == "full span")]
            for mm, mk in ((main, "*"), (main0, "x")):
                if len(mm):
                    a.scatter(mm.index, mm.slope_sd, s=60, marker=mk, color="black", zorder=5)
            a.axhline(0, color="#444", lw=.7)
            a.set_title(f"{PARL_LABEL[p]} - {'arousal' if axn == 'A' else 'valence'}\n"
                        f"{len(s)} specs: {pos.mean()*100:.0f}% >0, {neg.mean()*100:.0f}% <0 (CI excl. 0)", fontsize=7.5)
            a.set_xticks([])
            if c == 0:
                a.set_ylabel("slope, SD per decade")
            row = dict(source=p, outcome=axn, n_specs=len(s), share_pos_sig=pos.mean(), share_neg_sig=neg.mean(),
                       median_slope_sd=s.slope_sd.median(), min_slope_sd=s.slope_sd.min(), max_slope_sd=s.slope_sd.max())
            # the same shares on the Task 2 basis only (T0, T1 = a_nocue), and split by sample (substantive rows =
            # main; all rows + row-type dummies).
            for suffix, m in (("_t0t1", s.version.isin(list(VERSIONS))),
                              ("_t0t1_substantive", s.version.isin(list(VERSIONS)) & (s["sample"] == MAIN_SAMPLE)),
                              ("_t0t1_allrows", s.version.isin(list(VERSIONS)) & s["sample"].str.startswith("all rows")),
                              ("_allrows", s["sample"].str.startswith("all rows"))):
                q = s[m]
                row.update({f"n_specs{suffix}": int(len(q)), f"share_pos_sig{suffix}": float((q.sd_lo > 0).mean()),
                            f"share_neg_sig{suffix}": float((q.sd_hi < 0).mean()),
                            f"median_slope_sd{suffix}": float(q.slope_sd.median())})
            summary.append(row)
    # bottom: which choice moves the estimate most (median slope by choice, arousal)
    a = fig.add_subplot(gs[2, :])
    dims = ["version", "controls", "sample", "window"]
    rows, labels = [], []
    for dim in dims:
        for val in spec[dim].unique():
            rows.append([spec[(spec[dim] == val) & (spec.source == p) & (spec.outcome == "A")].slope_sd.median()
                         for p in PARL])
            labels.append(f"{dim}: {val}")
    M = np.array(rows)
    lim = np.nanmax(np.abs(M))
    im = a.imshow(M.T, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    a.set_yticks(range(5))
    a.set_yticklabels([PARL_LABEL[p] for p in PARL], fontsize=7)
    a.set_xticks(range(len(labels)))
    a.set_xticklabels(labels, rotation=60, ha="right", fontsize=6)
    a.grid(False)
    fig.colorbar(im, ax=a, label="median arousal slope (SD/dec)", shrink=.9, pad=.01)
    a.set_title("Arousal: median slope over all specifications that share one choice (rows = parliaments)", fontsize=8)
    fig.suptitle("F7  Specification curve: is the trend robust to score version, controls, sample and window?  "
                 "(orange = CI above 0, blue = below 0, grey = includes 0; * = T1 main, x = T0 main)",
                 fontweight="bold", fontsize=10)
    fig.text(0.01, 0.955, STAMP, fontsize=6, color="#555")
    fig.savefig(os.path.join(FIG, "F7_full_spec_curve.png"), bbox_inches="tight")
    plt.close(fig)
    dump(pd.DataFrame(summary), "F7_spec_curve_summary")


# ---------------------------------------------------------------------------------------------- main
if __name__ == "__main__":
    t0 = time.time()
    rng = np.random.default_rng(SEED)
    acc = {k: [] for k in ("slopes", "years", "gelbach", "spec", "theme_gap", "theme_slope", "shift", "theme_year")}
    sds = []
    for p in PARL:
        o = analyse_parliament(p, rng)
        for k in acc:
            acc[k] += o[k]
        sds.append(dict(source=p, n_rows=o["n"], n_substantive=o["n_sub"], **{f"rows_{k}": v for k, v in o["row_types"].items()},
                        **{f"sd_{c}": v for c, v in o["sd"].items()}))
        print(f"{p}: n={o['n']:,}  ({time.time() - t0:.0f}s)", flush=True)
    df = {k: pd.DataFrame(v) for k, v in acc.items()}
    dump(df["slopes"], "F1_full_slopes", "slope per decade, year-clustered 95% CI; slope_sd = in the parliament's speech-level SD")
    dump(df["years"], "F1_full_year_means", "adjusted = year FE + length bins + 10 theme flags + lexicon coverage; z on own scale")
    dump(df["gelbach"], "F2_full_gelbach", "Gelbach 2016; CIs = year (cluster) bootstrap (999)")
    dump(df["shift"], "F2_full_shift_share", "exact two-period shift-share; CIs = year (cluster) bootstrap (999)")
    dump(df["theme_gap"], "F4_full_theme_gaps", "with vs without theme: year FE + length bins + other themes; year-clustered CI")
    dump(df["theme_slope"], "F4_full_theme_slopes", "within-theme slope per decade, length bins + coverage, year-clustered CI")
    dump(df["theme_year"], "F4_full_theme_year_parliament", "web table: theme x year x parliament; *_z = length-adjusted, own-scale z; T1_A = T1 arousal without cue points (a_nocue)")
    dump(df["spec"], "F7_spec_curve", "every slope under score version x controls x sample x window")
    dump(pd.DataFrame(sds), "F0_full_sd_by_parliament", "speech-level SD of each score (base sample)")
    fig_f1(df["years"], df["slopes"])
    fig_f2(df["gelbach"], df["shift"])
    fig_f4(df["theme_gap"], df["theme_slope"], df["slopes"])
    fig_f7(df["spec"])
    pd.set_option("display.width", 250)
    s = df["slopes"]
    print(s[(s.window == "full span")][["source", "version", "outcome", "model", "slope_sd", "sd_lo", "sd_hi", "slope_per_decade",
                                        "G", "N"]].round(4).to_string())
    print(f"done in {time.time() - t0:.0f}s")
