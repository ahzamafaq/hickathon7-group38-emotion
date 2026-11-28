"""F8 (track 5, quick look): "LLM-style language" markers by half-year, 2015-2026.  Hi!ckathon #7, group38.

Wording rule: we measure **LLM-style language** (words that large language models are known to over-use); we never
claim a speech was LLM-written.  People now also *say* these words (Yakura et al.), and these are transcribed speeches.

Method (excess vocabulary, after Kobak et al. 2025, Science Advances; no detector, no LLM, no pre-trained model):
  * rows: substantive (>= 20 words, not procedural), 2015-2026, Assemblee, Senat, US Congress (the only parliaments
    with data after Nov 2022; UK ends 2019, Italy Sep 2022); US "Mr./Ms. NAME." prefixes stripped;
  * document frequency of each word per half-year (share of rows containing it), accents folded, lower case;
  * counterfactual: linear trend fitted on 2017H1-2022H1 (11 half-years, before ChatGPT's release on 30 Nov 2022),
    projected to 2023H1+; excess = observed - counterfactual; z = excess / (binomial SE + trend prediction SE);
  * an A-PRIORI marker list (fixed below, before looking at the results) + a data-driven top list of excess words;
  * negative control: frequent function words (should show no excess).
Run: python analysis/f8_llm_style.py   (~3-5 min, < 2.5 GB)
"""
from __future__ import annotations

import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import themes as T  # noqa: E402
from full_trends import ART, COLOR, FIG, PARL_LABEL, dump, stamp  # noqa: E402

from paths import CACHE  # noqa: E402
SOURCES = ["assemblee", "senat", "us_congress"]
LANG = {"assemblee": "fr", "senat": "fr", "us_congress": "en"}
PRE = (2017 * 2, 2022 * 2)            # half-year index h = 2*year + (month > 6): 2017H1 .. 2022H1
FIRST_POST = 2023 * 2                 # 2023H1
# A-priori markers, fixed before looking at the data.  EN: Kobak et al. 2025 name "delves", "showcasing",
# "underscores" among the strongest excess words of 2024 abstracts; the other words are our own choice from words
# commonly reported as LLM-favoured (unverified).  FR: our own translation-equivalents (unverified as LLM markers).
MARKERS = {
    "en": ["delve", "delves", "delving", "underscore", "underscores", "underscoring", "showcase", "showcases",
           "showcasing", "pivotal", "intricate", "meticulous", "meticulously", "commendable", "noteworthy", "realm",
           "tapestry", "multifaceted", "seamless", "seamlessly", "testament", "bolster", "bolstering", "foster",
           "fostering", "leverage", "leveraging", "navigate", "navigating", "landscape", "streamline", "holistic",
           "paramount", "nuanced", "groundbreaking", "transformative", "unwavering", "invaluable", "vibrant",
           "endeavor", "endeavors", "notably", "additionally", "furthermore", "moreover", "enhance", "enhancing",
           "robust", "crucial", "comprehensive"],
    "fr": ["crucial", "cruciale", "cruciales", "cruciaux", "primordial", "primordiale", "incontournable",
           "incontournables", "holistique", "robuste", "robustes", "levier", "leviers", "synergie", "synergies",
           "ecosysteme", "ecosystemes", "perenne", "perennite", "resilience", "resilient", "transversal",
           "transversale", "novateur", "novatrice", "innovant", "innovante", "souligner", "soulignant", "outre",
           "surcroit", "favoriser", "optimiser", "inclusif", "inclusive", "dynamique", "approche", "garantir",
           "renforcer", "accompagner"],
}
CEREMONIAL = {"en": r"\b(?:tribute|honou?r(?:ing|s)?|congratulat\w*|anniversary|in memory of|celebrat\w*|recogniz\w*|recognis\w*)\b",
              "fr": r"\b(?:hommage|felicit\w*|anniversaire|memoire de|celebr\w*)\b"}
CONTROL = {"en": ["the", "and", "that", "this", "which", "with"], "fr": ["les", "des", "que", "qui", "est", "pour"]}
_US_PREFIX = re.compile(r"^((?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)*"
                        r"(?:\s+of\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)?\.)\s+")


def load(src: str) -> pd.DataFrame:
    fr = (pl.scan_parquet(os.path.join(ART, "frame_full.parquet"))
          .filter((pl.col("source") == src) & (pl.col("year") >= 2015) & (pl.col("row_type") == "substantive")
                  & pl.col("month").is_not_null())
          .select("id", "year", "month", "n_words").collect())
    txt = pl.concat([pl.scan_parquet(os.path.join(CACHE, f"{sp}_text.parquet")).select(pl.col("id").cast(pl.Utf8), "clean_text")
                     .join(fr.lazy(), on="id", how="inner").collect() for sp in ("train", "test")])
    d = txt.to_pandas()
    frac = float(os.environ.get("HK38_DEBUG_FRAC", "1"))          # < 1 only for quick debugging runs
    if frac < 1:
        d = d.sample(frac=frac, random_state=38).reset_index(drop=True)
    d["h"] = d["year"].astype(int) * 2 + (d["month"].astype(int) > 6).astype(int)
    if src == "us_congress":
        d["clean_text"] = [t[m.end():] if (m := _US_PREFIX.match(t)) else t for t in d["clean_text"]]
    d["clean_text"] = [T.fold(t).lower() for t in d["clean_text"]]
    return d


def doc_freq(d: pd.DataFrame):
    """Binary bag of words -> per-half-year document frequencies (halves x vocab)."""
    cv = CountVectorizer(binary=True, token_pattern=r"(?u)\b[a-z][a-z'-]{2,}\b", min_df=int(os.environ.get("HK38_MIN_DF", "30")), dtype=np.int32)
    M = cv.fit_transform(d["clean_text"])
    halves = np.sort(d["h"].unique())
    G = sparse.csr_matrix((np.ones(len(d)), (np.searchsorted(halves, d["h"].to_numpy()), np.arange(len(d)))),
                          shape=(len(halves), len(d)))
    DF = np.asarray((G @ M).todense(), dtype=float)
    N = np.asarray(G.sum(axis=1)).ravel()
    return halves, N, cv.get_feature_names_out(), DF, M


def counterfactual(halves: np.ndarray, f: np.ndarray, N: np.ndarray):
    """Linear trend on the pre-period per column of f (halves x k); returns projection and its prediction SE."""
    pre = (halves >= PRE[0]) & (halves <= PRE[1])
    x = halves[pre].astype(float)
    Xd = np.column_stack([np.ones(len(x)), x - x.mean()])
    B, *_ = np.linalg.lstsq(Xd, f[pre], rcond=None)
    resid = f[pre] - Xd @ B
    s2 = (resid ** 2).sum(0) / max(len(x) - 2, 1)
    XtXi = np.linalg.inv(Xd.T @ Xd)
    Xa = np.column_stack([np.ones(len(halves)), halves - x.mean()])
    cf = Xa @ B
    lev = np.einsum("ij,jk,ik->i", Xa, XtXi, Xa)
    se_pred = np.sqrt(np.outer(1 + lev, s2))
    return cf, se_pred


def main() -> None:
    marker_rows, word_rows, excess_rows = [], [], []
    for src in SOURCES:
        d = load(src)
        halves, N, vocab, DF, M = doc_freq(d)
        f = DF / N[:, None]
        cf, se_pred = counterfactual(halves, f, N)
        post = halves >= FIRST_POST
        lang = LANG[src]
        # data-driven excess words
        fpost = (DF[post].sum(0) / N[post].sum())
        cfpost = (cf[post] * N[post, None]).sum(0) / N[post].sum()
        se_b = np.sqrt(np.clip(fpost * (1 - fpost), 1e-12, None) / N[post].sum())
        se_t = np.sqrt((se_pred[post] ** 2 * N[post, None]).sum(0) / N[post].sum())
        exc = fpost - cfpost
        z = exc / np.sqrt(se_b ** 2 + se_t ** 2)
        fpre = DF[(halves >= PRE[0]) & (halves <= PRE[1])].sum(0) / N[(halves >= PRE[0]) & (halves <= PRE[1])].sum()
        ok = (fpost >= 1e-3) | (fpre >= 1e-3)
        order = np.argsort(-np.where(ok, z, -np.inf))[:60]
        for rank, k in enumerate(order):
            excess_rows.append(dict(source=src, rank=rank + 1, word=vocab[k], f_pre=fpre[k], f_post=fpost[k],
                                    counterfactual_post=cfpost[k], excess=exc[k], ratio=fpost[k] / max(cfpost[k], 1e-6),
                                    z=z[k], a_priori_marker=vocab[k] in MARKERS[lang]))
        # a-priori marker measures per half-year.  Rows got longer (US) or shorter (Assemblee) after 2022, and a longer
        # row contains more words of any kind, so the raw share is length-confounded: we also report (b) the share
        # standardised to the pre-period length mix, (c) marker tokens per 1,000 words, (d) the share among rows that
        # are not ceremonial (tributes / congratulations, where prepared text is most likely).
        vi = {w: i for i, w in enumerate(vocab)}
        mk = [vi[w] for w in MARKERS[lang] if w in vi]
        has = (np.asarray(M[:, mk].sum(axis=1)).ravel() > 0).astype(float)
        hidx = np.searchsorted(halves, d["h"].to_numpy())
        nw = d["n_words"].to_numpy(float)
        lbin = np.digitize(nw, [50, 100, 200])
        pre_m = (d["h"].to_numpy() >= PRE[0]) & (d["h"].to_numpy() <= PRE[1])
        wbin = np.bincount(lbin[pre_m], minlength=4) / pre_m.sum()
        cnt = CountVectorizer(vocabulary=[w for w in MARKERS[lang] if w in vi], token_pattern=r"(?u)\b[a-z][a-z'-]{2,}\b")
        tok = np.asarray(cnt.transform(d["clean_text"]).sum(axis=1)).ravel()
        cer = d["clean_text"].str.contains(CEREMONIAL[lang], regex=True).to_numpy()
        meas = {}
        k_h = np.bincount(hidx, weights=has, minlength=len(halves))
        meas["share (raw)"] = (k_h / N, np.sqrt((k_h / N) * (1 - k_h / N) / N))
        st_val, st_se = np.zeros(len(halves)), np.zeros(len(halves))
        for b in range(4):
            nb = np.bincount(hidx, weights=(lbin == b).astype(float), minlength=len(halves))
            kb = np.bincount(hidx, weights=has * (lbin == b), minlength=len(halves))
            pb = np.divide(kb, nb, out=np.zeros_like(kb), where=nb > 0)
            st_val += wbin[b] * pb
            st_se += wbin[b] ** 2 * np.divide(pb * (1 - pb), nb, out=np.zeros_like(pb), where=nb > 0)
        meas["share (length-standardised)"] = (st_val, np.sqrt(st_se))
        tw = np.bincount(hidx, weights=nw, minlength=len(halves))
        tk = np.bincount(hidx, weights=tok, minlength=len(halves))
        meas["marker tokens per 1,000 words"] = (1000 * tk / tw, 1000 * np.sqrt(tk) / tw)
        nn = np.bincount(hidx, weights=(~cer).astype(float), minlength=len(halves))
        kn = np.bincount(hidx, weights=has * (~cer), minlength=len(halves))
        pn = kn / nn
        meas["share, non-ceremonial rows"] = (pn, np.sqrt(pn * (1 - pn) / nn))
        for mname, (val, se) in meas.items():
            cf_s, se_s = counterfactual(halves, val[:, None], N)
            for i, h in enumerate(halves):
                marker_rows.append(dict(source=src, measure=mname, half=f"{h // 2}H{h % 2 + 1}", h=int(h),
                                        n_rows=int(N[i]), value=val[i], lo=val[i] - 1.96 * se[i], hi=val[i] + 1.96 * se[i],
                                        counterfactual=cf_s[i, 0], cf_lo=cf_s[i, 0] - 1.96 * se_s[i, 0],
                                        cf_hi=cf_s[i, 0] + 1.96 * se_s[i, 0],
                                        share_ceremonial=float(cer[hidx == i].mean()),
                                        median_words=float(np.median(nw[hidx == i])),
                                        period="pre (fit)" if PRE[0] <= h <= PRE[1] else ("post" if h >= FIRST_POST else "other")))
        for w in MARKERS[lang] + CONTROL[lang]:
            if w not in vi:
                continue
            k = vi[w]
            for i, h in enumerate(halves):
                word_rows.append(dict(source=src, word=w, kind="marker" if w in MARKERS[lang] else "control",
                                      half=f"{h // 2}H{h % 2 + 1}", h=int(h), f=f[i, k], counterfactual=cf[i, k]))
        print(src, "rows:", len(d), "vocab:", len(vocab), "markers in vocab:", len(mk), flush=True)
        del d, M, DF
    mr, wr, er = pd.DataFrame(marker_rows), pd.DataFrame(word_rows), pd.DataFrame(excess_rows)
    # summary per marker word: post excess and z
    summ = []
    for (src, w), g in wr.groupby(["source", "word"]):
        gp = g[g.h >= FIRST_POST]
        n_post = mr[(mr.source == src) & (mr.h >= FIRST_POST) & (mr.measure == "share (raw)")].set_index("h").n_rows
        ww = n_post.reindex(gp.h).to_numpy()
        summ.append(dict(source=src, word=w, kind=g.kind.iloc[0], f_pre=g[(g.h >= PRE[0]) & (g.h <= PRE[1])].f.mean(),
                         f_post=np.average(gp.f, weights=ww), cf_post=np.average(gp.counterfactual, weights=ww),
                         excess=np.average(gp.f - gp.counterfactual, weights=ww)))
    summ = pd.DataFrame(summ)
    summ["ratio"] = summ.f_post / summ.cf_post.clip(lower=1e-6)
    dump(mr, "F8_llm_style_marker_share", "share of substantive rows with >= 1 a-priori LLM-style marker word, per half-year")
    dump(wr, "F8_llm_style_marker_words", "document frequency per marker / control word and half-year, with counterfactual")
    dump(summ, "F8_llm_style_marker_summary", "post-2023 observed vs counterfactual per word")
    dump(er, "F8_excess_words_top60", "top-60 words by excess z, post-2023 vs the 2017H1-2022H1 trend; read before interpreting")
    figure(mr, er, summ)
    pd.set_option("display.width", 250)
    print(mr[mr.h >= 2021 * 2].pivot_table(index=["source", "half"], columns="measure", values="value").round(4).to_string())
    print(mr[mr.h >= 2023 * 2].pivot_table(index=["source", "half"], columns="measure", values="counterfactual").round(4).to_string())
    print(er[er["rank"] <= 30].round(5).to_string())
    print(summ[summ.excess.abs() > 0].sort_values(["source", "excess"], ascending=[True, False]).round(5).to_string())


def figure(mr: pd.DataFrame, er: pd.DataFrame, summ: pd.DataFrame) -> None:
    fig, axs = plt.subplots(1, 4, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.4, 1, 1, 1]})
    a = axs[0]
    for src in SOURCES:
        s = mr[(mr.source == src) & (mr.measure == "share (length-standardised)")].sort_values("h")
        x = s.h / 2
        a.errorbar(x, 100 * s.value, yerr=[100 * (s.value - s.lo), 100 * (s.hi - s.value)],
                   fmt="o-", ms=3, color=COLOR[src], lw=1, label=PARL_LABEL[src])
        a.fill_between(x, 100 * s.cf_lo, 100 * s.cf_hi, color=COLOR[src], alpha=.12)
        a.plot(x, 100 * s.counterfactual, ls=":", color=COLOR[src], lw=1)
    a.axvline(2022 + 11 / 12, color="#444", lw=.8, ls="--")
    a.text(2022 + 11 / 12, a.get_ylim()[1], " ChatGPT", fontsize=7, va="top")
    a.set_xlabel("half-year")
    a.set_ylabel("% of substantive rows with >= 1 a-priori marker\n(standardised to the 2017-22 length mix)")
    a.set_title("A-priori LLM-style markers (dotted = 2017-22 trend, band 95%)", fontsize=8.5)
    a.legend(fontsize=7)
    for a, src in zip(axs[1:], SOURCES):
        s = er[(er.source == src)].head(20).iloc[::-1]
        a.barh(s.word, 1000 * s.excess, color=np.where(s.a_priori_marker, "#D55E00", COLOR[src]))
        a.set_xlabel("excess rows per 1,000 (2023+ vs trend)")
        a.set_title(f"{PARL_LABEL[src]}: top-20 excess words\n(orange = a-priori marker; read: mostly topics?)", fontsize=8)
        a.tick_params(axis="y", labelsize=6.5)
    fig.suptitle("F8  Track 5 quick look: 'LLM-style language' after Nov 2022 (excess vocabulary; not a detector)",
                 fontweight="bold", fontsize=10)
    fig.tight_layout(rect=(0, .03, 1, .94))
    stamp(fig)
    fig.savefig(os.path.join(FIG, "F8_full_llm_style.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
