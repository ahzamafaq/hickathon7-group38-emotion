"""Push-2 directions (Sat 28 Nov evening), x0 score functions in final_model's external-direction contract.

  sitting_V, sitting_A    sitting mood: mean of our F3 score (z per language, fixed constants) over the train speeches
                          of the same sitting (source x date), shrunk by n / (n + 5); 0 for a sitting with no train speech
  student_A_skel          skeleton text student (the 150 most frequent tokens kept, every other token "_", 1-3-grams),
                          ridge on our F3 arousal score
  student_V_full,         full-text student (every token, 1-2-grams), ridge on our F3 valence / arousal score
  student_A_full

Students: hashed TF-IDF n-grams (2**20 buckets, sublinear tf, idf and l2 norm as fitted), 5 fold models by
crc32(text) % 5, all trained from scratch on the test speeches with our own score as teacher (no labels, no
pre-trained model). Params (one folder): sitting_<T>.json and stu_<T>_<view>_<lang>.npz.
Build: analysis/push2/p05_build.py.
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


def sitting_key(df: pd.DataFrame) -> np.ndarray:
    return np.array([f"{s}|{d}" for s, d in zip(df["source"].astype(object), df["date"].astype(object))])


def _sitting(df: pd.DataFrame, params_dir: Path, tgt: str) -> np.ndarray:
    tab = json.loads((Path(params_dir) / f"sitting_{tgt}.json").read_text())
    m = tab["mean_shrunk"]
    return np.array([m.get(k, 0.0) for k in sitting_key(df)], np.float64)


def sitting_V(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _sitting(df, params_dir, "V")


def sitting_A(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _sitting(df, params_dir, "A")


def _student(df: pd.DataFrame, params_dir: Path, tag: str) -> np.ndarray:
    from sklearn.feature_extraction.text import HashingVectorizer
    import scipy.sparse as sp
    fr = fm.is_fr(df)
    tx = df["clean_text"].fillna("").astype(str).to_numpy()
    out = np.zeros(len(df))
    for lg, m in (("fr", fr), ("en", ~fr)):
        if not m.any():
            continue
        mod = np.load(Path(params_dir) / f"{tag}_{lg}.npz", allow_pickle=True)
        ng = tuple(int(x) for x in mod["ngram"])
        keep = set(str(w) for w in mod["kept"])
        toks = (TOK.findall((US_PREFIX.sub("", t) if lg == "en" else t).lower()) for t in tx[m])
        docs = [" ".join(w if w in keep else "_" for w in d) for d in toks] if keep else [" ".join(d) for d in toks]
        hv = HashingVectorizer(n_features=int(mod["n_features"]), ngram_range=ng, alternate_sign=False, norm=None,
                               token_pattern=r"\S+", lowercase=False, dtype=np.float32)
        X = hv.transform(docs).tocsr(); X.data = 1 + np.log(X.data); X = X @ sp.diags(mod["idf"].astype(np.float32))
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); nrm[nrm == 0] = 1; X = (sp.diags(1 / nrm) @ X).tocsr()
        fold = np.array([zlib.crc32(t.encode()) % 5 for t in tx[m]]); p = np.zeros(int(m.sum()))
        for k in range(5):
            if (fold == k).any():
                p[fold == k] = mod["mu_folds"][k] + X[fold == k] @ mod["coef_folds"][k]
        out[m] = p
    return out


def student_A_skel(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student(df, params_dir, "stu_A_skel")


def student_V_full(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student(df, params_dir, "stu_V_full")


def student_A_full(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student(df, params_dir, "stu_A_full")


# ------------------------------------------------------------------ cue v2 (hand-written cue lists, analysis/push2/p07_cue_lists.py)
_CUE_PAT = {}


def _cue_count(low: pd.Series, m: np.ndarray, rx: str) -> np.ndarray:
    pat = _CUE_PAT.setdefault(rx, re.compile(r"(?<![^\W\d_])(?:" + rx + r")"))
    return low[m].str.count(pat).to_numpy(float)


def cue_sides(df: pd.DataFrame, spec: dict, lists: dict) -> dict:
    """Density of each side of one cue family: sum over its lists of matches / words (gated lists only where the gate
    list matched; with max_words, 0 for longer texts)."""
    fr = fm.is_fr(df)
    low = df["clean_text"].fillna("").astype(str).str.lower().reset_index(drop=True)
    nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
    cnt = {}
    for side in ("high", "low"):
        for nm in spec[side] + list(spec.get("gate", {}).values()):
            if nm in cnt:
                continue
            c = np.zeros(len(df))
            for lg, m in (("fr", fr), ("en", ~fr)):
                if m.any():
                    c[m] = _cue_count(low, m, lists[nm][f"regex_{lg}"])
            cnt[nm] = c
    out = {}
    for side in ("high", "low"):
        if not spec[side]:
            continue
        x = np.zeros(len(df))
        for nm in spec[side]:
            g = spec.get("gate", {}).get(nm)
            x += np.where(cnt[g] > 0, cnt[nm], 0.0) if g else cnt[nm]
        x = x / nw
        if spec.get("max_words"):
            x = np.where(nw <= spec["max_words"], x, 0.0)
        out[side] = x
    return out


def cue_transform(x: np.ndarray, fr: np.ndarray, st: dict) -> np.ndarray:
    return np.clip(fm.zlang_const(np.log1p(x / st["q"]), fr, st["mu_sd"]), -5, 5)


def _cue_x0(df: pd.DataFrame, params_dir: Path, fam: str) -> np.ndarray:
    P = json.loads((Path(params_dir) / "cue_v2.json").read_text())
    spec = P["families"][fam]; fr = fm.is_fr(df)
    sides = cue_sides(df, spec, P["lists"])
    z = {s: cue_transform(x, fr, P["stats"][fam][s]) for s, x in sides.items()}
    return z.get("high", 0.0) - z.get("low", 0.0)


def cue_V_mourn(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _cue_x0(df, params_dir, "V_mourn")


def cue_V_verdict(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _cue_x0(df, params_dir, "V_verdict")


def cue_A_conflict(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _cue_x0(df, params_dir, "A_conflict")


def cue_A_proc(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _cue_x0(df, params_dir, "A_proc")


def cue_V_shrink(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    """Procedural-text shrink (valence): x = -1[procedure cue and <= max_words words] * zK, zK = our known lexicon blend
    (raw, T4c, PL, each z per language) z per language, fixed test constants. In boilerplate (giving the floor, putting
    to the vote, yielding time) the lexicon deviation is mostly noise: a positive score means pulling it in helps."""
    P = json.loads((Path(params_dir) / "cue_v2.json").read_text()); sh = P["shrink"]
    fr = fm.is_fr(df)
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df))["V"]
    K = sum(w * fm.zlang_const(np.nan_to_num(ks[s], nan=sh["shape_lang"][s]["FR"][0]), fr, sh["shape_lang"][s]) for s, w in sh["weights"].items())
    zK = fm.zlang_const(K, fr, sh["blend_lang"])
    dens = cue_sides(df, P["families"]["A_proc"], P["lists"])["low"]
    low = df["clean_text"].fillna("").astype(str).str.lower().reset_index(drop=True)
    nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
    p = ((dens > 0) & (nw <= sh["max_words"])).astype(float)
    return -p * zK


def cue_A_mourn(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _cue_x0(df, params_dir, "A_mourn")


# ------------------------------------------------------------------ mask / char view students (analysis/push2/p11_mask_student.py)
# mask: every word of the lexicon behind the provided nrc_* features (EN NRC VAD v2.1 unigrams, FR NRC VAD French
# translation) becomes "zzlex"; the lexicon is shipped only as 64-bit blake2b hashes (lexmask_hashes.npz), not as words.
# char: character 3-5-grams (char_wb) of the skeleton text (the 150 most frequent tokens kept, others "_").
_LEXMASK = {}


def _h64(w: str) -> int:
    import hashlib
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")


def _lexmask(params_dir: Path, lg: str):
    key = (str(params_dir), lg)
    if key not in _LEXMASK:
        lex = set(int(x) for x in np.load(Path(params_dir) / "lexmask_hashes.npz")[lg]); memo = {}

        def f(w):
            r = memo.get(w)
            if r is None:
                r = memo[w] = "zzlex" if _h64(w) in lex else w
            return r
        _LEXMASK[key] = f
    return _LEXMASK[key]


def _student_view(df: pd.DataFrame, params_dir: Path, tag: str) -> np.ndarray:
    from sklearn.feature_extraction.text import HashingVectorizer
    import scipy.sparse as sp
    fr = fm.is_fr(df)
    tx = df["clean_text"].fillna("").astype(str).to_numpy()
    out = np.zeros(len(df))
    for lg, m in (("fr", fr), ("en", ~fr)):
        if not m.any():
            continue
        mod = np.load(Path(params_dir) / f"{tag}_{lg}.npz", allow_pickle=True)
        view = str(mod["view"]); ng = tuple(int(x) for x in mod["ngram"])
        toks = (TOK.findall((US_PREFIX.sub("", t) if lg == "en" else t).lower()) for t in tx[m])
        if view == "mask":
            mk = _lexmask(params_dir, lg)
            docs = [" ".join(mk(w) for w in d) for d in toks]
            hv = HashingVectorizer(n_features=int(mod["n_features"]), ngram_range=ng, alternate_sign=False, norm=None,
                                   token_pattern=r"\S+", lowercase=False, dtype=np.float32)
        else:
            keep = set(str(w) for w in mod["kept"])
            docs = [" ".join(w if w in keep else "_" for w in d) for d in toks]
            hv = HashingVectorizer(n_features=int(mod["n_features"]), analyzer="char_wb", ngram_range=ng, alternate_sign=False,
                                   norm=None, lowercase=False, dtype=np.float32)
        X = hv.transform(docs).tocsr(); X.data = 1 + np.log(X.data); X = X @ sp.diags(mod["idf"].astype(np.float32))
        nrm = np.sqrt(np.asarray(X.multiply(X).sum(1)).ravel()); nrm[nrm == 0] = 1; X = (sp.diags(1 / nrm) @ X).tocsr()
        fold = np.array([zlib.crc32(t.encode()) % 5 for t in tx[m]]); p = np.zeros(int(m.sum()))
        for k in range(5):
            if (fold == k).any():
                p[fold == k] = mod["mu_folds"][k] + X[fold == k] @ mod["coef_folds"][k]
        out[m] = p
    return out


def student_V_mask(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student_view(df, params_dir, "stu_V_mask")


def student_A_mask(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student_view(df, params_dir, "stu_A_mask")


def student_V_char(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    return _student_view(df, params_dir, "stu_V_char")


def cue_V_shrink2(df: pd.DataFrame, params_dir: Path) -> np.ndarray:
    """Boilerplate shrink, part 2 (valence): what V_shrink did not cover. Texts of at most 40 words with a boilerplate cue
    but no V_shrink procedure cue: p = 1; longer texts: p = min(1, boilerplate matches / sentences). x = -p * zK, zK the
    lexicon blend of V_shrink. Lists: shrink2.json (analysis/push2/p11_shrink2_lists.py)."""
    S = json.loads((Path(params_dir) / "shrink2.json").read_text())
    P = json.loads((Path(params_dir) / "cue_v2.json").read_text()); sh = P["shrink"]
    fr = fm.is_fr(df)
    ks = fm.known_shapes(df, fr, fm.t4c_scores(df))["V"]
    K = sum(w * fm.zlang_const(np.nan_to_num(ks[s], nan=sh["shape_lang"][s]["FR"][0]), fr, sh["shape_lang"][s]) for s, w in sh["weights"].items())
    zK = fm.zlang_const(K, fr, sh["blend_lang"])
    low = df["clean_text"].fillna("").astype(str).str.lower().reset_index(drop=True)
    nw = low.str.count(r"[^\W\d_]+").clip(lower=1).to_numpy(float)
    nb, n1 = np.zeros(len(df)), np.zeros(len(df))
    for lg, m in (("fr", fr), ("en", ~fr)):
        if m.any():
            nb[m] = _cue_count(low, m, S["boiler"][lg])
            n1[m] = _cue_count(low, m, P["lists"]["procedure_lo"][f"regex_{lg}"])
    ns = low.str.count(r"[.!?;]+").to_numpy(float) + 1.0
    short = nw <= S["rule"]["max_words_short"]
    p = np.where(short, ((nb > 0) & (n1 == 0)).astype(float), np.minimum(1.0, nb / ns))
    return -p * zK
