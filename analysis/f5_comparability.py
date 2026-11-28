"""F5: does the emotion measure behave the same across parliaments and over time?  Hi!ckathon #7, group38.

Our exploratory analysis already showed the 6-factor structure of the emotion block is congruent across parliaments (Tucker >= 0.91)
and warned that the shared English lexicon partly forces it.  This script does NOT redo that.  It adds three checks
that matter for comparing TRENDS:
  1. **Over time within a parliament** (drift, Rodman 2020).  A one-factor model (sklearn FactorAnalysis) per period
     does not work here: every fit stopped without converging and nrc_*_mean loaded exactly 1.000 (a Heywood case),
     so we do not use its "congruence >= 0.999".  Instead:
     (a) **profile drift** = the check that matters: per period (thirds of the span; Assemblee: its three transcript-
         format eras), the Spearman profile of each score with the 12 en_* cue densities, and its Tucker congruence
         with the parliament's first period ("does the score relate to thanks / negation / confrontation the same way
         over time?").  Caveat: en_* cues come from the same machine translation as the FR/IT scores;
     (b) PC1 loadings of the correlation matrix of each 8-indicator block (an eigendecomposition: always defined).
         Kept as a table only: the indicators are summaries of the same word scores, so their congruence is close to
         tautological and is NOT evidence that the measure's meaning is stable.
  2. **Convergent pattern across parliaments** (a nomological check): within-parliament Spearman correlations of T0 / T1
     valence and arousal with translation-based, non-NRC cue densities (en_* family; native_* are invalid
     for Italy); then the congruence of these correlation profiles between parliaments.  Caveat: en_* word lists and
     NRC share words, so part of the agreement is shared vocabulary.
  3. **Reliability per parliament**: mean T1 shrinkage reliability (rel = share of a row's score kept as signal) and
     the number of rows per year, i.e. why yearly means are precise even when rows are noisy.
Run: python analysis/f5_comparability.py   (~1-2 min, < 1.5 GB)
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
from full_trends import ART, COLOR, FIG, PARL, PARL_LABEL, dump, stamp  # noqa: E402

from paths import CACHE  # noqa: E402
BLOCK_A = ["nrc_A_mean", "nrc_A_median", "nrc_A_q10", "nrc_A_q90", "nrc_A_fraction_above_060",
           "nrc_A_fraction_below_040", "ctx_arousal_mean_negative", "ctx_arousal_mean_positive"]
BLOCK_V = ["nrc_V_mean", "nrc_V_median", "nrc_V_q10", "nrc_V_q90", "nrc_V_fraction_above_060",
           "nrc_V_fraction_below_040", "ctx_extreme_positive_fraction", "ctx_extreme_negative_fraction"]
EN = ["en_positive_frame_density", "en_negative_frame_density", "en_confrontation_density", "en_cooperation_density",
      "en_thanks_density", "en_emphasis_density", "en_intensifier_density", "en_certainty_density",
      "en_hedging_density", "en_pronoun_you_density", "en_negation_density", "en_polite_address_density"]
MAX_ROWS = 60_000
SEED = 38


def load(parl: str) -> pd.DataFrame:
    """Substantive rows (>= 10 NRC words) of one parliament with the indicator blocks, en_* cues and scores."""
    fr = os.path.join(ART, "frame_italy.parquet" if parl == "italy" else "frame_full.parquet")
    meta = (pl.scan_parquet(fr).filter((pl.col("source") == parl) & (pl.col("row_type") == "substantive")
                                       & (pl.col("n_hits") >= 10) & pl.col("year").is_not_null())
            .select("id", "split", "year", "format_era", "T0_A", "T0_V", "T1_A_nocue", "T1_A", "T1_V", "T1_relA", "T1_relV").collect())
    parts = []
    for sp in (["italy"] if parl == "italy" else ["train", "test"]):
        parts.append(pl.scan_parquet(os.path.join(CACHE, f"{sp}_num.parquet"))
                     .select(pl.col("id").cast(pl.Utf8), *BLOCK_A, *BLOCK_V, *EN).collect())
    num = pl.concat(parts)
    out = meta.join(num, on="id", how="inner").to_pandas()
    frac = float(os.environ.get("HK38_DEBUG_FRAC", "1"))
    return out.sample(frac=frac, random_state=SEED).reset_index(drop=True) if frac < 1 else out


def pc1(X: np.ndarray) -> np.ndarray:
    """PC1 loadings (eigenvector x sqrt(eigenvalue)) of the correlation matrix; sign: first indicator positive."""
    w, V = np.linalg.eigh(np.corrcoef(X, rowvar=False))
    L = V[:, -1] * np.sqrt(w[-1])
    return L if L[0] >= 0 else -L


def periods(d: pd.DataFrame, parl: str) -> dict[str, np.ndarray]:
    if parl == "assemblee":
        return {f"format era {e}": (d.format_era == e).to_numpy() for e in (1, 2, 3)}
    yrs = np.sort(d.year.unique())
    cuts = np.array_split(yrs, 3)
    return {f"{c[0]}-{c[-1]}": d.year.isin(c).to_numpy() for c in cuts}


def main() -> None:
    rng = np.random.default_rng(SEED)
    rng_p = np.random.default_rng(SEED + 1)      # own stream for the profile drift, so the other draws do not change
    drift, conv, rel, pdrift = [], [], [], []
    for p in PARL:
        d = load(p)
        # 1a. profile drift: score x en_* cue Spearman profile per period, congruence with the first period
        SC = ["T0_A", "T0_V", "T1_A_nocue", "T1_V"]
        profs = {}
        for per, m in periods(d, p).items():
            idx = np.where(m)[0]
            if len(idx) < int(os.environ.get("HK38_MIN_PERIOD", "2000")):
                continue
            idx = rng_p.choice(idx, min(len(idx), MAX_ROWS), replace=False)
            profs[per] = (d.iloc[idx][SC + EN].rank().corr().loc[SC, EN], len(idx))
        if profs:
            first = list(profs)[0]
            for per, (R, n) in profs.items():
                for sc in SC:
                    pdrift.append(dict(source=p, score=sc, period=per, n_rows=n, first_period=first,
                                       tucker_vs_first=xp.tucker(R.loc[sc].to_numpy(), profs[first][0].loc[sc].to_numpy()),
                                       pearson_vs_first=float(np.corrcoef(R.loc[sc], profs[first][0].loc[sc])[0, 1]),
                                       **{f"rho_{c}": R.loc[sc, c] for c in EN}))
        # 1b. PC1 structure of the indicator blocks (table only; near-tautological, see docstring)
        for bname, block in (("arousal block", BLOCK_A), ("valence block", BLOCK_V)):
            loads = {}
            for per, m in periods(d, p).items():
                idx = np.where(m)[0]
                if len(idx) < int(os.environ.get("HK38_MIN_PERIOD", "2000")):
                    continue
                idx = rng.choice(idx, min(len(idx), MAX_ROWS), replace=False)
                loads[per] = pc1(d.iloc[idx][block].to_numpy(float))
            if not loads:
                continue
            first = list(loads)[0]
            for per, L in loads.items():
                drift.append(dict(source=p, block=bname, period=per, n=int(periods(d, p)[per].sum()),
                                  method="PC1 of the correlation matrix (structure only, not meaning)",
                                  tucker_vs_first=xp.tucker(L, loads[first]), first_period=first,
                                  **{f"load_{c}": v for c, v in zip(block, L)}))
        # 2. convergent pattern with en_* cues (Spearman, substantive rows, subsample for speed)
        idx = rng.choice(len(d), min(len(d), 3 * MAX_ROWS), replace=False)
        s = d.iloc[idx]
        SC = ["T0_A", "T0_V", "T1_A_nocue", "T1_V", "T1_A"]
        R = s[SC + EN].rank().corr().loc[SC, EN]
        for sc in R.index:
            for c in EN:
                conv.append(dict(source=p, score=sc, cue=c, spearman=R.loc[sc, c], n=len(s)))
        # 3. reliability and yearly precision
        g = d.groupby("year").size()
        rel.append(dict(source=p, n_substantive_10hits=len(d), mean_rel_A=d.T1_relA.mean(), mean_rel_V=d.T1_relV.mean(),
                        median_rows_per_year=float(g.median()), min_rows_per_year=int(g.min()),
                        sd_T1_A=d.T1_A.std(), sd_T1_V=d.T1_V.std(),
                        se_year_mean_T1_A_sd_units=float(1 / np.sqrt(g.median()))))
        print(p, len(d), flush=True)
    drift, conv, rel, pdrift = pd.DataFrame(drift), pd.DataFrame(conv), pd.DataFrame(rel), pd.DataFrame(pdrift)
    # congruence of correlation profiles between parliaments
    prof = []
    for sc in ("T0_A", "T0_V", "T1_A_nocue", "T1_V", "T1_A"):
        M = conv[conv.score == sc].pivot(index="cue", columns="source", values="spearman")[PARL]
        for i, a in enumerate(PARL):
            for b in PARL[i + 1:]:
                prof.append(dict(score=sc, a=a, b=b, profile_congruence=xp.tucker(M[a].to_numpy(), M[b].to_numpy()),
                                 profile_pearson=float(np.corrcoef(M[a], M[b])[0, 1])))
    prof = pd.DataFrame(prof)
    dump(drift, "F5_full_drift_loadings", "PC1 loadings of each 8-indicator block per period; Tucker vs the first period. "
         "Structure only: the indicators summarise the same word scores, so high congruence is expected by construction "
         "(one-factor fits did not converge and are not used)")
    dump(pdrift, "F5_full_drift_profiles", "per period: Spearman of each score with the 12 en_* cue densities; Tucker "
         "congruence of the period's profile with the first period's (en_* share the machine translation with FR scores)")
    dump(conv, "F5_full_convergent_en_cues", "within-parliament Spearman of scores with en_* cue densities")
    dump(prof, "F5_full_profile_congruence", "congruence of the score-cue correlation profiles between parliaments")
    dump(rel, "F5_full_reliability", "T1 shrinkage reliability; rows per year")
    figure(pdrift, conv, prof)
    pd.set_option("display.width", 250)
    print(drift[["source", "block", "period", "n", "tucker_vs_first"]].round(3).to_string())
    print(pdrift[["source", "score", "period", "n_rows", "tucker_vs_first", "pearson_vs_first"]].round(3).to_string())
    print(prof.round(3).to_string())
    print(rel.round(3).to_string())


def figure(pdrift: pd.DataFrame, conv: pd.DataFrame, prof: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.5, 1]})
    a = axs[0]
    for k, (sc, mk) in enumerate((("T1_A_nocue", "o"), ("T1_V", "s"))):
        for i, p in enumerate(PARL):
            s = pdrift[(pdrift.source == p) & (pdrift.score == sc)]
            a.plot(np.arange(len(s)) + i * 0.04, s.tucker_vs_first, marker=mk, color=COLOR[p], ls="-" if k == 0 else "--",
                   label=f"{PARL_LABEL[p]}" if k == 0 else None, ms=4)
    a.axhline(.95, color="#444", lw=.7, ls=":")
    a.set_xticks([0, 1, 2])
    a.set_xticklabels(["1st period", "2nd", "3rd"])
    a.set_ylabel("congruence of the score-cue profile\nwith the parliament's 1st period")
    a.set_title("1. Same relation to non-lexicon cues over time?\n(T1; solid = arousal, dashed = valence; "
                "Assemblee: format eras)", fontsize=8.5)
    a.legend(fontsize=6.5)
    a = axs[1]
    sc = "T1_A_nocue"
    M = conv[conv.score == sc].pivot(index="cue", columns="source", values="spearman")[PARL]
    M2 = conv[conv.score == "T1_V"].pivot(index="cue", columns="source", values="spearman")[PARL]
    MM = pd.concat([M.add_prefix("A:"), M2.add_prefix("V:")], axis=1)
    lim = np.nanmax(np.abs(MM.to_numpy()))
    im = a.imshow(MM.to_numpy(), cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    a.set_yticks(range(len(MM)))
    a.set_yticklabels([c.replace("en_", "").replace("_density", "") for c in MM.index], fontsize=7)
    a.set_xticks(range(MM.shape[1]))
    a.set_xticklabels([c.split(":")[0] + ":" + PARL_LABEL[c.split(":")[1]].split(" ")[0] for c in MM.columns],
                      rotation=60, ha="right", fontsize=6.5)
    a.grid(False)
    fig.colorbar(im, ax=a, shrink=.8, label="Spearman with T1 score")
    a.set_title("2. T1 arousal (A) and valence (V) vs translation-based cue densities", fontsize=8.5)
    a = axs[2]
    for k, sc in enumerate(("T0_A", "T1_A_nocue", "T1_A", "T0_V", "T1_V")):
        s = prof[prof.score == sc]
        a.scatter(np.full(len(s), k) + np.linspace(-.2, .2, len(s)), s.profile_congruence, s=12, color="#555")
    a.set_xticks(range(5))
    a.set_xticklabels(["T0 A", "T1 A\n(no cue)", "T1 A\n(with cue)", "T0 V", "T1 V"])
    a.axhline(.95, color="#444", lw=.7, ls=":")
    a.set_ylabel("congruence of correlation profiles (pairs of parliaments)")
    a.set_title("3. Same cue pattern in every parliament?", fontsize=8.5)
    fig.suptitle("F5  Does the measure behave the same? (cue pattern over time and across parliaments)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F5_full_comparability.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
