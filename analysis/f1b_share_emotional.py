"""F1b: an Algan-style "share of emotional speeches" per year, on our scores.  Hi!ckathon #7, group38.

Algan et al. report the share of Assemblee speeches classified as emotional rising from 27 % (2007) to 40 % (2022), with an
LLM classifier we cannot use.  Our closest analogue without labels: the share of substantive speeches (>= 20 words, not
procedural) whose score is above the parliament's own 75th percentile in its first five years.  By construction the share
is 25 % in that base period; a rise means the whole distribution moved up.  Arousal (T0, T1 without cue points) and
"intensity" |V - median V| (T0, T1).  95 % Wilson CIs; the year-to-year spread is the honest uncertainty.
Caveats: the Assemblee changed its transcript format in mid-2013 and in 2021, Italy in 2013 and 2018; such breaks
move these shares too, so read the shares within an era.
Run: python analysis/f1b_share_emotional.py   (< 1 min, < 1 GB)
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
from f3_theatre import wilson  # noqa: E402
from full_trends import ART, COLOR, FIG, PARL, PARL_LABEL, dump, stamp  # noqa: E402

SCORES = {"T0 arousal": "T0_A", "T1 arousal (no cue points)": "T1_A_nocue", "T0 intensity |V-med|": "T0_I",
          "T1 intensity |V-med|": "T1_I"}


def main() -> None:
    rows = []
    for p in PARL:
        f = os.path.join(ART, "frame_italy.parquet" if p == "italy" else "frame_full.parquet")
        d = (pl.scan_parquet(f).filter((pl.col("source") == p) & (pl.col("row_type") == "substantive")
                                       & pl.col("year").is_not_null())
             .select("year", "format_era", "T0_A", "T0_V", "T1_A_nocue", "T1_V").collect().to_pandas())
        d["T0_I"] = (d.T0_V - d.T0_V.median()).abs()
        d["T1_I"] = (d.T1_V - d.T1_V.median()).abs()
        y0 = d.year.min()
        base = d[d.year <= y0 + 4]
        for name, col in SCORES.items():
            thr = base[col].quantile(0.75)
            hi = d[col] > thr
            g = hi.groupby(d.year).agg(["sum", "size"])
            lo, up = wilson(g["sum"].to_numpy(float), g["size"].to_numpy(float))
            for k, (yr, r) in enumerate(g.iterrows()):
                rows.append(dict(source=p, score=name, year=int(yr), n=int(r["size"]), share=r["sum"] / r["size"],
                                 lo=lo[k], hi=up[k], base_years=f"{y0}-{y0 + 4}", threshold=thr))
    df = pd.DataFrame(rows)
    dump(df, "F1b_share_emotional", "share of substantive speeches above the parliament's own base-period 75th percentile")
    fig, axs = plt.subplots(1, 4, figsize=(16, 3.8), sharey=True)
    for a, name in zip(axs, SCORES):
        for p in PARL:
            s = df[(df.source == p) & (df.score == name) & (df.n >= 200)]
            a.plot(s.year, 100 * s.share, "-o", ms=2.5, color=COLOR[p], label=PARL_LABEL[p], lw=1.2)
            a.fill_between(s.year, 100 * s.lo, 100 * s.hi, color=COLOR[p], alpha=.15)
        a.axhline(25, color="#444", lw=.7, ls=":")
        a.set_title(name, fontsize=9)
        a.set_xlabel("year")
    axs[0].set_ylabel("% of substantive speeches above the\nparliament's first-5-years 75th percentile")
    axs[0].legend(fontsize=6.5)
    fig.suptitle("F1b  Share of 'high-emotion' speeches per year (dotted = 25 % by construction in each parliament's "
                 "first five years)", fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .04, 1, .93))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F1b_full_share_emotional.png"))
    plt.close(fig)
    pd.set_option("display.width", 220)
    print(df.pivot_table(index=["source", "year"], columns="score", values="share").round(3).to_string())


if __name__ == "__main__":
    main()
