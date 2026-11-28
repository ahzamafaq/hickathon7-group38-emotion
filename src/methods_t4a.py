"""T4a: recover the word-level lexicon from the organisers' aggregates, then rescore every speech from its words.

1. **Lexicon recovery (per language: en = UK + US, fr = assemblée + sénat, it = Italy).**
   For speech i, ``hits_i = sum_w c_iw * h_w`` and ``nrc_X_mean_i * hits_i = sum_w c_iw * u_w``. Here ``c_iw`` is
   the count of word w in the raw ``clean_text`` (the organisers' tokenizer: letter runs, casefolded), ``h_w`` is
   1 if w is an NRC word and ``u_w = h_w * value_w``. Both are linear, so ``h`` and ``u`` are recovered by sparse
   damped least squares (LSQR). One row per distinct text, video placeholders excluded. 90 % of the texts are used
   for the fit, and reconstruction error is measured on the held-out 10 %.
   - English: the organisers scored the same English words, so recovery should be close to exact.
   - French / Italian: they scored a machine translation, so ``h_w`` and ``u_w`` form an *induced* map
     (expected NRC hits and value-sum per source-language word).
2. **Rescoring** from the *cleaned* text (no US speaker prefix, no stage directions):
   - sentence by sentence;
   - word value ``v_w = u_w / h_w``;
   - negation: words within 3 tokens after a negator have the deviation beyond the neutral band |v-0.5| <= 0.10
     flipped with VADER's -0.74 (valence only);
   - extremes: words outside the band weigh 2;
   - sentence mean = weighted mean over the sentence's lexicon mass;
   - speech score: **length-weighted** mean over sentences (weight = tokens; main) or **unweighted** (variant).
3. **Empirical-Bayes shrinkage** as in T1b: per-row noise = Smyth-moderated within-speech word variance / hits,
   per-source prior fitted on distinct texts. Arousal then gets T1's cue increments.

Parameters: ``$HK_OUT/params/t4a_lexicon_{en,fr,it}.json`` (word: h, uV, uA) and ``$HK_OUT/params/t4a_params.json``.
Run: ``python src/methods_t4a.py`` (~9 min, peak ~6 GB)
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import scipy.sparse as sp
from scipy.sparse.linalg import lsqr
from sklearn.feature_extraction.text import CountVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_t1 as t1  # noqa: E402
import methods_t1b as t1b  # noqa: E402
import text_clean as tc  # noqa: E402
from hk_utils import ARTIFACTS, CACHE, track  # noqa: E402
from methods_t0 import PARAMS_DIR, load_split  # noqa: E402

COLS = t1.T1_COLS
LANG_SOURCES = {"en": ["uk_commons", "us_congress"], "fr": ["assemblee", "senat"], "it": ["italy"]}
TOKEN_PATTERN = r"(?u)[^\W\d_]+"
MIN_DF = 2
H_MIN = 0.05            # words with recovered hit mass below this are treated as non-lexicon
SEED = 38
NEUTRAL_HALF_BAND = t1.NEUTRAL_HALF_BAND
VADER_NEG = t1.VADER_NEG
GAMMA = t1.GAMMA


# ---------------------------------------------------------------------------------------------------------------
# 1. lexicon recovery
# ---------------------------------------------------------------------------------------------------------------
def load_with_text(split: str, cols: list[str]) -> pd.DataFrame:
    """``load_split`` + ``clean_text``."""
    df = load_split(split, cols)
    txt = pq.read_table(CACHE / f"{split}_text.parquet").to_pandas()
    return df.merge(txt, on="id", how="left", validate="one_to_one")


def recover_lexicon(df: pd.DataFrame, lang: str) -> tuple[dict, dict]:
    """Recover (h, uV, uA) per word for one language from distinct raw texts; return lexicon and fit report."""
    dd = df[~tc.is_placeholder(df["clean_text"])].drop_duplicates("clean_text").reset_index(drop=True)
    rng = np.random.default_rng(SEED)
    hold = rng.random(len(dd)) < 0.10
    vec = CountVectorizer(token_pattern=TOKEN_PATTERN, lowercase=True, min_df=MIN_DF, dtype=np.float32)
    c_fit = vec.fit_transform(dd.loc[~hold, "clean_text"]).tocsr()
    c_hold = vec.transform(dd.loc[hold, "clean_text"]).tocsr()
    vocab = vec.get_feature_names_out()
    n = np.rint(np.expm1(dd["nrc_hit_count_log"].to_numpy(np.float64)))
    targets = {"h": n, "uV": dd["nrc_V_mean"].to_numpy(np.float64) * n,
               "uA": dd["nrc_A_mean"].to_numpy(np.float64) * n}
    sol, report = {}, {"lang": lang, "distinct_texts": int(len(dd)), "fit_rows": int((~hold).sum()),
                       "holdout_rows": int(hold.sum()), "vocab": int(len(vocab)), "nnz": int(c_fit.nnz)}
    for k, y in targets.items():
        t0 = time.time()
        res = lsqr(c_fit, y[~hold], damp=1e-3, atol=1e-8, btol=1e-8, iter_lim=600)
        sol[k] = res[0]
        report[f"lsqr_{k}"] = {"iters": int(res[2]), "seconds": round(time.time() - t0, 1)}
    h = np.clip(sol["h"], 0, None)
    if lang == "en":
        # English rows were scored on these very words, so h is 0 or 1: snap it, then re-solve the values on the
        # NRC words only (a smaller, better-conditioned problem).
        nrc = h >= 0.5
        h = nrc.astype(np.float64)
        c_n = c_fit[:, nrc]
        report["snapped_nrc_words"] = int(nrc.sum())
        report["fit_hits_exact_share"] = float(np.mean(np.abs(c_fit @ h - n[~hold]) < 0.5))
        for k in ("uV", "uA"):
            t0 = time.time()
            res = lsqr(c_n, targets[k][~hold], damp=1e-4, atol=1e-10, btol=1e-10, iter_lim=1500)
            u = np.zeros(len(vocab))
            u[nrc] = res[0]
            sol[k] = u
            report[f"lsqr_{k}_stage2"] = {"iters": int(res[2]), "seconds": round(time.time() - t0, 1)}
    # held-out reconstruction (with the clipped / snapped h)
    nh = c_hold @ h
    sv, sa = c_hold @ sol["uV"], c_hold @ sol["uA"]
    nt = n[hold]
    ok = (nt >= 1) & (nh >= 0.5)
    report["holdout_rows_scored"] = int(ok.sum())
    report["holdout_rows_with_hits"] = int((nt >= 1).sum())
    vt, at = dd.loc[hold, "nrc_V_mean"].to_numpy()[ok], dd.loc[hold, "nrc_A_mean"].to_numpy()[ok]
    with np.errstate(divide="ignore", invalid="ignore"):
        vr, ar = sv[ok] / np.maximum(nh[ok], 1e-6), sa[ok] / np.maximum(nh[ok], 1e-6)
    report["holdout"] = {
        "hits_r2": float(1 - np.sum((nh - nt) ** 2) / np.sum((nt - nt.mean()) ** 2)),
        "hits_share_abs_err_lt_0.5": float(np.mean(np.abs(nh - nt) < 0.5)),
        "V_mean_pearson": float(np.corrcoef(vr, vt)[0, 1]), "V_mean_mae": float(np.mean(np.abs(vr - vt))),
        "A_mean_pearson": float(np.corrcoef(ar, at)[0, 1]), "A_mean_mae": float(np.mean(np.abs(ar - at))),
        "V_share_abs_err_lt_0.01": float(np.mean(np.abs(vr - vt) < 0.01)),
        "rows_with_hits": int(ok.sum()),
    }
    keep = h >= H_MIN
    lex = {w: [round(float(h[i]), 4), round(float(sol["uV"][i]), 4), round(float(sol["uA"][i]), 4)]
           for i, w in enumerate(vocab) if keep[i]}
    report["lexicon_words"] = int(keep.sum())
    report["h_ge_0.9_words"] = int((h >= 0.9).sum())
    return lex, report


# ---------------------------------------------------------------------------------------------------------------
# 2. rescoring
# ---------------------------------------------------------------------------------------------------------------
def lexicon_arrays(lex: dict) -> tuple[list[str], dict]:
    """Vocabulary (plain + NEG_ forms) and per-entry arrays used by the sparse rescoring."""
    words = list(lex)
    h = np.array([lex[w][0] for w in words])
    v = np.clip(np.array([lex[w][1] for w in words]) / h, 0, 1)
    a = np.clip(np.array([lex[w][2] for w in words]) / h, 0, 1)
    d = v - 0.5
    d_eff = np.sign(d) * np.maximum(np.abs(d) - NEUTRAL_HALF_BAND, 0.0)
    v_neg = np.clip(v + (VADER_NEG - 1.0) * d_eff, 0, 1)
    vv = np.concatenate([v, v_neg])
    aa = np.concatenate([a, a])
    hh = np.concatenate([h, h])
    wv = 1 + GAMMA * (np.abs(vv - 0.5) > NEUTRAL_HALF_BAND)
    wa = 1 + GAMMA * (np.abs(aa - 0.5) > NEUTRAL_HALF_BAND)
    vv_plain = np.concatenate([v, v])  # negation switched off
    wv_plain = 1 + GAMMA * (np.abs(vv_plain - 0.5) > NEUTRAL_HALF_BAND)
    arr = {"h": hh, "v": vv, "a": aa, "wv": wv, "wa": wa, "v_plain": vv_plain, "wv_plain": wv_plain}
    return words + ["neg_" + w for w in words], arr


def sentence_docs(texts: list[str], langs: list[str]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Explode rows into casefolded sentence docs (negated tokens prefixed ``neg_``); return docs, row idx, lengths."""
    docs, rows, lens = [], [], []
    for i, (t, lang) in enumerate(zip(texts, langs)):
        negs = tc.NEGATORS[lang]
        for s in tc.split_sentences(t):
            toks = tc.WORD_RE.findall(s.casefold())
            if not toks:
                continue
            if negs.intersection(toks):
                toks = tc.mark_negation(toks, lang)
                toks = [x.replace("NEG_", "neg_") for x in toks]
            docs.append(" ".join(toks))
            rows.append(i)
            lens.append(len(toks))
    return docs, np.asarray(rows), np.asarray(lens, dtype=np.float64)


def rescore(texts: pd.Series, langs: pd.Series, lexicons: dict) -> pd.DataFrame:
    """Raw (pre-shrinkage) lexicon scores per row: hits, length-weighted / unweighted / doc means, variances."""
    n_rows = len(texts)
    out = {k: np.full(n_rows, np.nan) for k in
           ("n_hat", "v_len", "a_len", "v_unw", "a_unw", "v_doc", "a_doc", "v_len_noneg", "var_v", "var_a")}
    texts = texts.fillna("").tolist()
    langs = langs.tolist()
    for lang in sorted(set(langs)):
        idx = np.array([i for i, l in enumerate(langs) if l == lang])
        if len(idx) == 0:
            continue
        vocab, arr = lexicon_arrays(lexicons[lang])
        docs, rows, lens = sentence_docs([texts[i] for i in idx], [lang] * len(idx))
        vec = CountVectorizer(vocabulary=vocab, token_pattern=r"(?u)\b\w+\b", lowercase=False, dtype=np.float64)
        m = vec.transform(docs).tocsr()
        h = arr["h"]
        s_h = m @ h
        s_hwv, s_hwa = m @ (h * arr["wv"]), m @ (h * arr["wa"])
        s_v, s_a = m @ (h * arr["wv"] * arr["v"]), m @ (h * arr["wa"] * arr["a"])
        s_hwvp = m @ (h * arr["wv_plain"])
        s_vp = m @ (h * arr["wv_plain"] * arr["v_plain"])
        s_v1, s_a1 = m @ (h * arr["v"]), m @ (h * arr["a"])           # unweighted sums for variances
        s_v2, s_a2 = m @ (h * arr["v"] ** 2), m @ (h * arr["a"] ** 2)
        has = s_h > 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            mv, ma = np.where(has, s_v / s_hwv, np.nan), np.where(has, s_a / s_hwa, np.nan)
            mvp = np.where(has, s_vp / s_hwvp, np.nan)
        # aggregate sentences to rows (sparse sums)
        n_loc = len(idx)
        agg = sp.csr_matrix((np.ones(len(rows)), (rows, np.arange(len(rows)))), shape=(n_loc, len(rows)))
        wlen = lens * has
        tot_len = agg @ wlen
        cnt = agg @ has.astype(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            v_len = (agg @ np.nan_to_num(mv * wlen)) / tot_len
            a_len = (agg @ np.nan_to_num(ma * wlen)) / tot_len
            vlp = (agg @ np.nan_to_num(mvp * wlen)) / tot_len
            v_unw = (agg @ np.nan_to_num(mv)) / cnt
            a_unw = (agg @ np.nan_to_num(ma)) / cnt
            tot_h = agg @ s_h
            v_doc = (agg @ s_v) / (agg @ s_hwv)
            a_doc = (agg @ s_a) / (agg @ s_hwa)
            mean_v1, mean_a1 = (agg @ s_v1) / tot_h, (agg @ s_a1) / tot_h
            var_v = (agg @ s_v2) / tot_h - mean_v1 ** 2
            var_a = (agg @ s_a2) / tot_h - mean_a1 ** 2
        for k, val in (("n_hat", tot_h), ("v_len", v_len), ("a_len", a_len), ("v_unw", v_unw), ("a_unw", a_unw),
                       ("v_doc", v_doc), ("a_doc", a_doc), ("v_len_noneg", vlp), ("var_v", np.maximum(var_v, 0)),
                       ("var_a", np.maximum(var_a, 0))):
            out[k][idx] = val
        del m, docs
        gc.collect()
    df = pd.DataFrame(out)
    df["n_hat"] = df["n_hat"].fillna(0.0)
    return df


# ---------------------------------------------------------------------------------------------------------------
# 3. empirical-Bayes shrinkage on the rescored means
# ---------------------------------------------------------------------------------------------------------------
def eb_noise(n_hat: np.ndarray, var: np.ndarray, d0: float, s02: float) -> np.ndarray:
    """Smyth-moderated within-speech variance / hits; inf where there is no lexicon mass."""
    d = np.maximum(n_hat - 1, 0)
    s2 = np.where(n_hat > 1, var * n_hat / np.maximum(n_hat - 1, 1e-6), 0.0)
    s2m = np.full_like(s2, s02) if np.isinf(d0) else (d0 * s02 + d * s2) / (d0 + d)
    with np.errstate(divide="ignore"):
        return np.where(n_hat >= 0.5, s2m / np.maximum(n_hat, 0.5), np.inf)


def fit_eb(raw: pd.DataFrame, src: np.ndarray, keys: list[tuple[str, str]]) -> dict:
    """Per-source (d0, s0², mu, tau²) for each (mean column, variance column) pair, on the given rows."""
    params = {}
    n_hat = raw["n_hat"].to_numpy()
    for s in np.unique(src):
        ms = (src == s) & (n_hat >= 0.5) & raw["v_len"].notna().to_numpy()
        p = {}
        for col, var_col in keys:
            var = raw[var_col].to_numpy()
            s2 = np.where(n_hat > 1, var * n_hat / np.maximum(n_hat - 1, 1e-6), 0.0)
            d0, s02 = t1b.smyth_prior(s2[ms], np.maximum(n_hat[ms] - 1, 0))
            se2 = eb_noise(n_hat[ms], var[ms], d0, s02)
            x = raw[col].to_numpy()[ms]
            tau2 = max(float(np.var(x) - np.mean(se2)), 1e-6)
            for _ in range(20):
                w = 1.0 / (tau2 + se2)
                mu = float(np.sum(w * x) / np.sum(w))
                new = max(float(np.mean((x - mu) ** 2) - np.mean(se2)), 1e-6)
                if abs(new - tau2) < 1e-10:
                    break
                tau2 = new
            p[col] = {"d0": d0, "s0_2": s02, "mu": mu, "tau2": tau2,
                      "mean_rel": float(np.mean(tau2 / (tau2 + se2))), "rows": int(ms.sum())}
        params[s] = p
    return params


EB_KEYS = [("v_len", "var_v"), ("a_len", "var_a"), ("v_unw", "var_v"), ("a_unw", "var_a"),
           ("v_len_noneg", "var_v"), ("v_doc", "var_v"), ("a_doc", "var_a")]


def apply_eb(raw: pd.DataFrame, src: np.ndarray, eb: dict) -> dict:
    """Posterior means for every EB key; rows without lexicon mass get the source prior."""
    out = {col: np.full(len(raw), np.nan) for col, _ in EB_KEYS}
    rel = {col: np.zeros(len(raw)) for col, _ in EB_KEYS}
    n_hat = raw["n_hat"].to_numpy()
    for s, p in eb.items():
        m = src == s
        if not m.any():
            continue
        for col, var_col in EB_KEYS:
            q = p[col]
            se2 = eb_noise(n_hat[m], raw[var_col].to_numpy()[m], q["d0"], q["s0_2"])
            x = raw[col].to_numpy()[m]
            r = np.where(np.isfinite(se2) & np.isfinite(x), q["tau2"] / (q["tau2"] + np.where(np.isfinite(se2),
                                                                                              se2, 1.0)), 0.0)
            out[col][m] = q["mu"] + r * (np.nan_to_num(x, nan=q["mu"]) - q["mu"])
            rel[col][m] = r
    return out | {f"rel_{k}": v for k, v in rel.items() if k in ("v_len", "a_len")}


def finish(raw: pd.DataFrame, df: pd.DataFrame, eb: dict) -> dict:
    """Final T4a outputs for rows of ``df`` (needs source + T1 cue columns) given their raw rescoring."""
    src = df["source"].to_numpy()
    post = apply_eb(raw, src, eb)
    cue = t1.cue_increment(df)
    placeholder = tc.is_placeholder(df["clean_text"].fillna(""))
    out = {
        "valence": post["v_len"], "arousal": post["a_len"] + cue,
        "v_unw": post["v_unw"], "a_unw": post["a_unw"] + cue,
        "v_noneg": post["v_len_noneg"], "v_doc": post["v_doc"], "a_doc": post["a_doc"] + cue,
        "v_raw": raw["v_len"].to_numpy(), "a_raw": raw["a_len"].to_numpy(),
        "n_hat": raw["n_hat"].to_numpy(), "rel_v": post["rel_v_len"], "rel_a": post["rel_a_len"],
        "placeholder": placeholder.astype(np.float32),
    }
    for k in ("valence", "v_unw", "v_noneg", "v_doc"):   # placeholders carry no speech: prior
        out[k] = np.where(placeholder, np.array([eb[s]["v_len"]["mu"] for s in src]), out[k])
    for k in ("arousal", "a_unw", "a_doc"):
        out[k] = np.where(placeholder, np.array([eb[s]["a_len"]["mu"] for s in src]), out[k])
    return out


def load_lexicons() -> dict:
    """Read the three saved lexicons."""
    return {lang: json.loads((PARAMS_DIR / f"t4a_lexicon_{lang}.json").read_text()) for lang in LANG_SOURCES}


def score(df: pd.DataFrame, params: dict) -> dict:
    """Score any rows that have clean_text, source, year and the T1 cue columns (live-check entry point)."""
    lex = params.get("_lexicons") or load_lexicons()
    cleaned = tc.clean_for_scoring(df["clean_text"].fillna(""), df["source"], df["year"])
    raw = rescore(cleaned, df["source"].map(tc.LANG), lex)
    return finish(raw, df, params["eb"])


def fit_and_save() -> dict:
    """Placeholder for the generic runner: T4a has its own ``main`` (lexicon recovery + cached rescoring)."""
    raise NotImplementedError("run src/methods_t4a.py directly")


COLS_TEXT = COLS


def main() -> None:
    """Recover lexicons, rescore all splits (cached), fit EB on distinct train+test texts, write scores."""
    report = {"started": time.strftime("%Y-%m-%d %H:%M")}
    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with track("T4a total") as st_all:
        lexicons = {}
        for lang, sources in LANG_SOURCES.items():
            with track(f"recover lexicon {lang}") as st:
                splits = ("italy",) if lang == "it" else ("train", "test")
                parts = [load_with_text(s, ["nrc_hit_count_log", "nrc_V_mean", "nrc_A_mean"]) for s in splits]
                df = pd.concat(parts, ignore_index=True)
                df = df[df["source"].isin(sources)]
                lex, rep = recover_lexicon(df, lang)
                del df, parts
                gc.collect()
            rep["runtime_s"], rep["peak_rss_mb"] = round(st["runtime_s"], 1), round(st["peak_rss_mb"])
            (PARAMS_DIR / f"t4a_lexicon_{lang}.json").write_text(json.dumps(lex))
            lexicons[lang] = lex
            report[f"lexicon_{lang}"] = rep
            print(json.dumps(rep), flush=True)
        raws = {}
        for split in ("train", "test", "italy"):
            with track(f"rescore {split}") as st:
                df = load_with_text(split, COLS)
                cleaned = tc.clean_for_scoring(df["clean_text"].fillna(""), df["source"], df["year"])
                raw = rescore(cleaned, df["source"].map(tc.LANG), lexicons)
                raw.insert(0, "id", df["id"].astype(str).to_numpy())
                raw.to_parquet(ARTIFACTS / f"t4a_raw_{split}.parquet", index=False)
                raws[split] = raw
            report[f"rescore_{split}_s"] = round(st["runtime_s"], 1)
        # EB fit on distinct texts (train+test for parliaments, Italy alone)
        eb = {}
        for group in (("train", "test"), ("italy",)):
            dfs = [load_with_text(s, ["nrc_hit_count_log"]) for s in group]
            meta = pd.concat(dfs, ignore_index=True)
            raw = pd.concat([raws[s] for s in group], ignore_index=True)
            first = ~meta.duplicated(subset=["source", "clean_text"]).to_numpy()
            first &= ~tc.is_placeholder(meta["clean_text"].fillna(""))
            eb.update(fit_eb(raw[first].reset_index(drop=True), meta["source"].to_numpy()[first], EB_KEYS))
        params = {"eb": eb, "constants": {"MIN_DF": MIN_DF, "H_MIN": H_MIN, "NEG_SCOPE": tc.NEG_SCOPE,
                                          "NEUTRAL_HALF_BAND": NEUTRAL_HALF_BAND, "VADER_NEG": VADER_NEG,
                                          "GAMMA": GAMMA}}
        (PARAMS_DIR / "t4a_params.json").write_text(json.dumps(params, indent=1))
        parts = []
        for split in ("train", "test", "italy"):
            df = load_with_text(split, COLS)
            out = finish(raws[split].drop(columns=["id"]), df, eb)
            sc = pd.DataFrame({"id": df["id"].astype(str).to_numpy(), "split": split,
                               "source": df["source"].to_numpy(), "year": df["year"].to_numpy()})
            for k, v in out.items():
                sc[k] = np.asarray(v, dtype=np.float32)
            parts.append(sc)
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(ARTIFACTS / "scores_T4a.parquet", index=False)
        report["scores_nonfinite"] = int((~np.isfinite(scores[["valence", "arousal"]].to_numpy())).sum())
    report.update(runtime_s=round(st_all["runtime_s"], 1), cpu_s=round(st_all["cpu_s"], 1),
                  peak_rss_mb=round(st_all["peak_rss_mb"]), energy_wh_green_algorithms=round(st_all["energy_wh"], 4))
    (ARTIFACTS / "run_T4a.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if not k.startswith("lexicon")}, indent=1, default=str))


if __name__ == "__main__":
    main()
