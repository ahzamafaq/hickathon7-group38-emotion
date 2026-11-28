"""F3: theatricality on the full data (track 4).  Hi!ckathon #7, group38.

Question: do the most charged speeches come with more audience reaction?

Two measures:
  A. **Reaction in transcript order (main).**  Rows are in sitting order (within a split), so for a substantive row
     (>= 20 words, not procedural, >= 10 NRC words) we ask whether the NEXT row of the same sitting is a short "!"
     interjection (<= 6 words with "!"), e.g. "Tres bien !", "C'est faux !".  This exists in every year, unlike the
     stage directions.  English transcripts almost never print "!", so for them we also use "next row <= 6 words".
     Caveat: train and test are separate id sequences (the split was made by text), so the "next" row of a split
     skips the other split's rows in between: the measure is diluted, not biased in a known direction.
  B. **In-text cues** (applause / laughter / interruption words inside the row).  Assemblee only, and only for the
     first transcript-format era (to May 2013), because stage directions vanish from the text in mid-2013: any
     trend across 2013 is an artefact, so none is computed.  Leakage: the lexicon was applied to a translation that
     contains the reaction word itself, so the gap is shown by length bin (a single word moves a long row little).

Scores: T0 (NRC means) and T1 arousal WITHOUT its cue increment (``T1_A_nocue``): T1's arousal adds points for the
row's own "!" and cue words, which would make A mechanical.  Every model: year fixed effects + length bins (+ format
era); 95% CIs clustered by year.
Run: python analysis/f3_theatre.py   (~1 min, < 1 GB)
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

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import xp  # noqa: E402
from full_trends import ART, COLOR, FIG, LEN_EDGES, LEN_LABELS, PARL4, PARL_LABEL, dump, stamp  # noqa: E402

SCORE = {"T0": ("T0_A", "T0_V"), "T1": ("T1_A_nocue", "T1_V")}
CUES = {"interruption_cue_present": "interruption/applause/laughter word", "native_applause_cue": "applause word",
        "native_laughter_cue": "laughter word", "native_interruption_cue": "interruption word"}


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    p = k / n
    den = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / den
    return c - h, c + h


def load() -> pd.DataFrame:
    cols = ["source", "split", "year", "format_era", "row_type", "n_words", "n_hits", "exclamation_present",
            "next_short_excl", "next_short", "has_next", *CUES, "T0_A", "T0_V", "T1_A_nocue", "T1_V", "T1_A"]
    d = (pl.scan_parquet(os.path.join(ART, "frame_full.parquet"))
         .filter((pl.col("n_hits") >= 1) & ~pl.col("video_only")).select(cols).collect().to_pandas())
    frac = float(os.environ.get("HK38_DEBUG_FRAC", "1"))          # < 1 only for quick debugging runs
    if frac < 1:
        d = d.sample(frac=frac, random_state=38).reset_index(drop=True)
    d["len_bin"] = pd.cut(d["n_words"].clip(lower=1), LEN_EDGES, right=False, labels=LEN_LABELS).astype(str)
    return d


def zs(x: pd.Series) -> np.ndarray:
    return ((x - x.mean()) / x.std()).to_numpy(np.float64)


def reaction(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Measure A: quintile table + fixed-effects linear probability models per parliament."""
    qrows, mrows = [], []
    for p in PARL4:
        s = d[(d.source == p) & (d.row_type == "substantive") & (d.n_hits >= 10) & d.has_next].copy()
        for ver, (a, v) in SCORE.items():
            for ax, col in (("A", a), ("V", v)):
                q = pd.qcut(s[col].rank(method="first"), 5, labels=[1, 2, 3, 4, 5]).astype(int)
                for out in ("next_short_excl", "next_short"):
                    g = s.groupby(q)[out].agg(["sum", "size"])
                    lo, hi = wilson(g["sum"].to_numpy(float), g["size"].to_numpy(float))
                    for k, (qq, r) in enumerate(g.iterrows()):
                        qrows.append(dict(source=p, version=ver, by=ax, outcome=out, quintile=int(qq), n=int(r["size"]),
                                          rate=r["sum"] / r["size"], lo=lo[k], hi=hi[k]))
            # LPM: outcome ~ z(A) + z(V) + length bins + format era + year FE (+ own "!" as a second spec)
            lb = s["len_bin"].to_numpy()
            base_cols = [zs(s[a]), zs(s[v])] + [(lb == b).astype(float) for b in LEN_LABELS[1:]] + \
                        [(s.format_era.to_numpy() == e).astype(float) for e in (2, 3)]
            names = ["zA", "zV", "lb1", "lb2", "lb3", "lb4", "era2", "era3"]
            for spec, extra, enames in (("year FE + length + era", [], []),
                                        ("... + row's own '!'", [s.exclamation_present.to_numpy(float)], ["own_excl"])):
                X = np.column_stack([np.ones(len(s))] + base_cols + extra)
                Y = s[["next_short_excl", "next_short"]].to_numpy(float)
                e = xp.YearXP(s.year.to_numpy(), X, Y, ["const"] + names + enames, ["next_short_excl", "next_short"])
                use = [c for c in e.usable(["const"] + names + enames) if c != "const"]
                r = e.fe_ols(use)
                for oi, out in enumerate(("next_short_excl", "next_short")):
                    base_rate = s[out].mean()
                    for term in ("zA", "zV"):
                        k = use.index(term)
                        mrows.append(dict(source=p, version=ver, outcome=out, spec=spec, term=term, n=len(s),
                                          base_rate=base_rate, pp_per_sd=100 * r["est"][k, oi],
                                          lo=100 * r["lo"][k, oi], hi=100 * r["hi"][k, oi], p=r["p"][k, oi],
                                          rel_per_sd=r["est"][k, oi] / base_rate, G=r["G"]))
    return pd.DataFrame(qrows), pd.DataFrame(mrows)


def intext(d: pd.DataFrame) -> pd.DataFrame:
    """Measure B: emotion of rows WITH an in-text reaction word vs without (Assemblee era 1; others only if n >= 100)."""
    rows = []
    for p in PARL4:
        s = d[(d.source == p) & (d.row_type != "procedural")]
        if p == "assemblee":
            s = s[s.format_era == 1]
        for cue, lab in CUES.items():
            for lbin in ["all"] + LEN_LABELS[2:]:
                ss = s if lbin == "all" else s[s.len_bin == lbin]
                n1 = int(ss[cue].sum())
                r0 = dict(source=p, window="2007-05/2013" if p == "assemblee" else "full span", cue=cue, cue_label=lab,
                          length=lbin, n_cue=n1, n=len(ss))
                if n1 < 100:
                    rows.append({**r0, "too_few": True})
                    continue
                lb = ss["len_bin"].to_numpy()
                X = np.column_stack([np.ones(len(ss)), ss[cue].to_numpy(float)] + [(lb == b).astype(float) for b in LEN_LABELS[1:]])
                ycols = ["T0_A", "T0_V", "T1_A_nocue", "T1_V", "T1_A"]
                e = xp.YearXP(ss.year.to_numpy(), X, ss[ycols].to_numpy(float), ["const", "cue", "lb1", "lb2", "lb3", "lb4"], ycols)
                use = [c for c in e.usable(["const", "cue", "lb1", "lb2", "lb3", "lb4"]) if c != "const"]
                r = e.fe_ols(use)
                k = use.index("cue")
                for j, yc in enumerate(ycols):
                    sdv = d.loc[(d.source == p) & (d.row_type == "substantive"), yc].std()
                    rows.append({**r0, "too_few": False, "score": yc, "gap_sd": r["est"][k, j] / sdv,
                                 "lo_sd": r["lo"][k, j] / sdv, "hi_sd": r["hi"][k, j] / sdv, "p": r["p"][k, j]})
    return pd.DataFrame(rows)


def figure(q: pd.DataFrame, m: pd.DataFrame, c: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8))
    a = axs[0]
    for p in ("assemblee", "senat"):
        for ver, ls in (("T0", "-"), ("T1", "--")):
            g = q[(q.source == p) & (q.version == ver) & (q.by == "A") & (q.outcome == "next_short_excl")]
            a.errorbar(g.quintile + (0.05 if ver == "T1" else 0), 100 * g.rate, yerr=[100 * (g.rate - g.lo), 100 * (g.hi - g.rate)],
                       ls=ls, marker="o", ms=3, color=COLOR[p], label=f"{PARL_LABEL[p]} {ver}")
    a.set_xlabel("arousal quintile of the speech (substantive rows, >= 10 lexicon words)")
    a.set_ylabel("% followed by a short '!' interjection")
    a.set_xticks([1, 2, 3, 4, 5])
    a.legend(fontsize=7)
    a.set_title("A. Reaction after the speech (French chambers)", fontsize=9)
    a = axs[1]
    sub = m[(m.spec == "year FE + length + era")]
    k, yt, yl = 0, [], []
    for out, olab in (("next_short_excl", "short '!' next"), ("next_short", "short row next")):
        for p in PARL4:
            if out == "next_short_excl" and p in ("uk_commons", "us_congress"):
                continue                                   # "!" is (almost) never printed in English transcripts
            for term, mk in (("zA", "o"), ("zV", "s")):
                for ver, off in (("T0", 0), ("T1", .18)):
                    r = sub[(sub.source == p) & (sub.outcome == out) & (sub.term == term) & (sub.version == ver)]
                    if not len(r):
                        continue
                    r = r.iloc[0]
                    a.errorbar(r.pp_per_sd, k + off, xerr=[[r.pp_per_sd - r.lo], [r.hi - r.pp_per_sd]], fmt=mk, ms=3.5,
                               color=COLOR[p], mfc="white" if ver == "T0" else COLOR[p], lw=.9)
                yt.append(k + .09)
                yl.append(f"{olab} | {PARL_LABEL[p].split(' ')[0]} | {'arousal' if term == 'zA' else 'valence'}")
                k += 1
        k += .7
    a.axvline(0, color="#444", lw=.8)
    a.set_yticks(yt)
    a.set_yticklabels(yl, fontsize=6)
    a.invert_yaxis()
    a.set_xlabel("percentage points per +1 SD of the score (open = T0, filled = T1)")
    a.set_title("B. Reaction models: year FE + length (+ era), CI by year", fontsize=9)
    a = axs[2]
    sub = c[(c.source == "assemblee") & (~c.too_few) & (c.score.isin(["T0_A", "T1_A_nocue"]))]
    k, yt, yl = 0, [], []
    for cue in CUES:
        for lbin in ["all"] + LEN_LABELS[2:]:
            for sc, off, mfc in (("T0_A", 0, "white"), ("T1_A_nocue", .2, None)):
                r = sub[(sub.cue == cue) & (sub.length == lbin) & (sub.score == sc)]
                if len(r):
                    r = r.iloc[0]
                    a.errorbar(r.gap_sd, k + off, xerr=[[r.gap_sd - r.lo_sd], [r.hi_sd - r.gap_sd]], fmt="o", ms=3.5,
                               color=COLOR["assemblee"], mfc=mfc, lw=.9)
            r = sub[(sub.cue == cue) & (sub.length == lbin)]
            if len(r):
                yt.append(k + .1)
                yl.append(f"{CUES[cue][:22]} | {lbin} (n={int(r.n_cue.iloc[0])})")
                k += 1
        k += .5
    a.axvline(0, color="#444", lw=.8)
    a.set_yticks(yt)
    a.set_yticklabels(yl, fontsize=6)
    a.invert_yaxis()
    a.set_xlabel("arousal gap, SD (open = T0, filled = T1 without cue points)")
    a.set_title("C. In-text reaction words, Assemblee 2007-May 2013 only", fontsize=9)
    fig.suptitle("F3  Are charged speeches followed by more reaction?  (full data; stage directions vanish in mid-2013, so no "
                 "cue trend is shown)", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F3_full_theatre.png"))
    plt.close(fig)


if __name__ == "__main__":
    d = load()
    q, m = reaction(d)
    c = intext(d)
    dump(q, "F3_full_reaction_quintiles", "P(next row of the same sitting is a short '!' interjection | quintile)")
    dump(m, "F3_full_reaction_models", "LPM, pp per SD of the score; year FE + length bins + format era; CI by year")
    dump(c, "F3_full_intext_cues", "Assemblee era 1 only for in-text cues; gap in SD of substantive rows")
    figure(q, m, c)
    pd.set_option("display.width", 250)
    print(q[(q.by == "A") & (q.outcome == "next_short_excl")].pivot_table(index=["source", "version"], columns="quintile",
                                                                          values="rate").round(4))
    print(m[m.spec == "year FE + length + era"].round(4).to_string())
    print(c[~c.too_few.astype(bool)].round(3).to_string())
