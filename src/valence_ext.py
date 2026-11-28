"""Three valence directions of the final model (bundle upload B1), as offline score functions.

x0 score functions (offline, raw columns + text + a params folder), used by final_model.py through the external
direction contract:
  lexicon_by_length  F = z_lang(our F2 valence model) standardised inside language x NRC-hit-count cells, cell means
                     kept at the pooled scale (built on the frozen F2 valence model rather than on the uploaded
                     P1/P2 columns, which contain the external word-list shape LX)
  skeleton_student   hashed TF-IDF 1-3-grams of the 150-most-frequent-token skeleton, ridge fold models (by crc32 of the
                     text; text_skelfreq_Fbc_{fr,en}.npz)
  ceremony_conflict  courtesy / ceremony cue density minus conflict cue density, our own regex lists
G (glove_lexV against the other three P3 families) is linear in our family directions and needs no function.
Build: src/valence_ship.py.
"""
from __future__ import annotations

import json
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

import final_model as fm

TOK = re.compile(r"[^\W\d_]+|\.\.\.|[?!….,;:()\[\]«»\"-]", re.UNICODE)
US_PREFIX = re.compile(r"^(?:Mr|Ms|Mrs|Miss|Dr)\.\s+[A-Z][A-Za-z'\-]*(?:\s+(?:of|de|la)?\s*[A-Z][A-Za-z'\-]*){0,3}\.\s+")


def _hits(df):
    return np.rint(np.expm1(df["nrc_hit_count_log"].to_numpy(np.float32).astype(np.float64)))


def cells_transform(F, hits, fr, prm):
    lab = np.digitize(hits, prm["edges"][1:], right=True)
    key = np.where(fr, "FR:", "EN:")
    cm = np.array([prm["cells"].get(k + str(int(b)), prm["cells_fallback"][k[:2]])[0] for k, b in zip(key, lab)])
    cs = np.array([prm["cells"].get(k + str(int(b)), prm["cells_fallback"][k[:2]])[1] for k, b in zip(key, lab)])
    return (F - cm) / cs + cm / prm["pooled_sd"]


def lexicon_by_length(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    prm = json.loads((Path(params_dir) / "lbl.json").read_text())
    P = json.loads((Path(params_dir) / "final_V.json").read_text())
    fr = fm.is_fr(df)
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df))
    X, _ = fm.atoms(df, fr, P, "V", ks, {})
    F = fm.zlang_const(X @ np.array(P["V"]["coef"]), fr, prm["F_lang"])
    return cells_transform(F, _hits(df), fr, prm)


def skeleton_student(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    from sklearn.feature_extraction.text import HashingVectorizer
    import scipy.sparse as sp
    fr = fm.is_fr(df)
    tx = df["clean_text"].fillna("").astype(str).to_numpy()
    hv = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 3), alternate_sign=False, norm=None, token_pattern=r"\S+",
                           lowercase=False, dtype=np.float32)
    out = np.zeros(len(df))
    for lg, m in (("fr", fr), ("en", ~fr)):
        if not m.any():
            continue
        mod = np.load(Path(params_dir) / f"text_skelfreq_Fbc_{lg}.npz", allow_pickle=True)
        keep = set(str(w) for w in mod["kept"])
        docs = [" ".join(w if w in keep else "_" for w in TOK.findall((US_PREFIX.sub("", t) if lg == "en" else t).lower())) for t in tx[m]]
        X = hv.transform(docs).tocsr(); X.data = 1 + np.log(X.data); X = X @ sp.diags(mod["idf"].astype(np.float32))
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); nrm[nrm == 0] = 1; X = sp.diags(1 / nrm) @ X
        fold = np.array([zlib.crc32(t.encode()) % 5 for t in tx[m]]); p = np.zeros(int(m.sum()))
        for k in range(5):
            if (fold == k).any():
                p[fold == k] = mod["mu_folds"][k] + X[fold == k] @ mod["coef_folds"][k]
        out[m] = p
    return out


def ceremony_conflict(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    meta = json.loads((Path(params_dir) / "cues_meta.json").read_text())
    fr = fm.is_fr(df)
    low = df["clean_text"].fillna("").astype(str).str.lower().reset_index(drop=True)
    nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
    zc = {}
    for nm, sg in (("pos", 1), ("neg", -1)):
        x = np.zeros(len(df))
        for name, c in meta["lists"].items():
            if c["sign"] != sg:
                continue
            for lg, m in (("fr", fr), ("en", ~fr)):
                if m.any():
                    x[m] += low[m].str.count(r"(?<![^\W\d_])(?:" + c[f"regex_{lg}"] + r")").to_numpy(float) / nw[m]
        st = meta[nm]
        zc[nm] = np.clip(fm.zlang_const(np.log1p(x / st["q"]), fr, st["mu_sd"]), -5, 5).astype(np.float32).astype(np.float64)
    return zc["pos"] - zc["neg"]
