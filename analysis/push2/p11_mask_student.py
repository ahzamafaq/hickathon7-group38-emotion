"""Mask-view text students (Sat 28 Nov evening): every lexicon word becomes "zzlex", every other word stays, so the
student cannot copy the lexicon reading of our score; it has to learn which NON-lexicon words and phrases go with it.
Lexicon word sets = the lists behind the provided nrc_* features: English NRC VAD v2.1 unigrams, French the NRC VAD
French translation (single words), lowercased. They are stored and shipped only as 64-bit blake2b hashes (the word lists
themselves are not redistributed; NRC licence). Same machinery as p04_student.py: hashed TF-IDF 1-2-grams, LSQR damp 1,
60 iterations, 5 folds by crc32(text) % 5 + one fit on every text, per language, test rows only, teacher = F3 of the
target, z per language, standardised inside (language x NRC-hit-count) cells ("Fbc"), unit weights.
  view mask : 1-2-grams of the masked text
  view char : character 3-5-grams (within word boundaries) of the skeleton text (150 most frequent tokens, others "_")
Usage: p11_mask_student.py <V|A> <mask|char>  -> shared/artifacts/push2/stu_<T>_<view>.npy, models/stu_<T>_<view>_<lang>.npz
       p11_mask_student.py hashes             -> shared/artifacts/push2/params/lexmask_hashes.npz"""
import hashlib, os, re, sys, time, zlib
from collections import Counter
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from scipy.sparse.linalg import lsqr, LinearOperator
from p01_span import HK, CACHE, SUB, COL, frame, zlang

# same constants as p04_student.py (which runs on import, so they are repeated here)
HB = [0, 1, 2, 3, 4, 5, 7, 10, 15, 25, 40, 70, 120, 200, 10 ** 9]
TOK = re.compile(r"[^\W\d_]+|\.\.\.|[?!….,;:()\[\]«»\"-]", re.UNICODE)
US_PREFIX = re.compile(r"^(?:Mr|Ms|Mrs|Miss|Dr)\.\s+[A-Z][A-Za-z'\-]*(?:\s+(?:of|de|la)?\s*[A-Z][A-Za-z'\-]*){0,3}\.\s+")
K_SKEL = 150


def cell_scale(K, hits, fr):
    lab = np.digitize(hits, HB[1:], right=True); x = np.zeros(len(K))
    for m0 in (fr, ~fr):
        for k in np.unique(lab[m0]):
            m = m0 & (lab == k); sd = K[m].std(); x[m] = (K[m] - K[m].mean()) / (sd if sd > 0 else 1.0)
    return x

OUT = f"{HK}/shared/artifacts/push2"; LEXD = f"{HK}/shared/external_lexicons"
HASHES = f"{OUT}/params/lexmask_hashes.npz"


def h64(w):
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")


def build_hashes():
    en = pd.read_csv(f"{LEXD}/nrc_vad_v2/NRC-VAD-Lexicon-v2.1/Unigrams/unigrams-NRC-VAD-Lexicon-v2.1.txt", sep="\t",
                     keep_default_na=False)["term"].astype(str).str.lower()
    fr = pd.read_csv(f"{LEXD}/nrc_vad_v1/NRC-VAD-Lexicon/OneFilePerLanguage/French-NRC-VAD-Lexicon.txt", sep="\t",
                     keep_default_na=False)["French Word"].astype(str).str.lower()
    out = {}
    for lg, s in (("en", en), ("fr", fr)):
        ws = {w for w in s if w and " " not in w and "'" not in w}
        out[lg] = np.array(sorted(h64(w) for w in ws), dtype=np.uint64)
        print(lg, "lexicon words", len(ws))
    np.savez_compressed(HASHES, en=out["en"], fr=out["fr"])
    return out


def masker(hashes):
    lex = set(int(x) for x in hashes); memo = {}

    def f(w):
        r = memo.get(w)
        if r is None:
            r = memo[w] = "zzlex" if h64(w) in lex else w
        return r
    return f


if __name__ == "__main__":
    if sys.argv[1] == "hashes":
        build_hashes(); sys.exit(0)
    tgt, view = sys.argv[1], sys.argv[2]
    HS = np.load(HASHES)
    tm, meta, fr = frame()
    f3 = pd.read_csv(f"{SUB}/group38_F3_features_final.csv", usecols=["id", COL[tgt]]); assert (f3.id.to_numpy() == tm).all()
    num = pd.read_parquet(f"{CACHE}/test_num.parquet", columns=["id", "nrc_hit_count_log"]); num["id"] = num.id.astype(np.int64)
    hits = np.rint(np.expm1(num.set_index("id").loc[tm].nrc_hit_count_log.to_numpy(np.float32).astype(np.float64)))
    T = zlang(cell_scale(zlang(f3[COL[tgt]].to_numpy(float), fr), hits, fr), fr)
    txt = pd.read_parquet(f"{CACHE}/test_text.parquet"); txt["id"] = txt.id.astype(np.int64)
    tx = txt.set_index("id").loc[tm].clean_text.fillna("").astype(str).to_numpy()
    pred = np.full(len(tm), np.nan)
    for lang, msk in (("fr", fr), ("en", ~fr)):
        t0 = time.time()
        idx = np.flatnonzero(msk)
        uq, first, inv = np.unique(tx[idx], return_index=True, return_inverse=True)
        toks = [TOK.findall((US_PREFIX.sub("", t) if lang == "en" else t).lower()) for t in uq]
        keep = []
        if view == "mask":
            mk = masker(HS[lang]); docs = [" ".join(mk(w) for w in d) for d in toks]
            share = float(np.mean([sum(w == "zzlex" for w in d.split()) / max(len(d.split()), 1) for d in docs[::50]]))
            hv = HashingVectorizer(n_features=2 ** 20, ngram_range=(1, 2), alternate_sign=False, norm=None, token_pattern=r"\S+",
                                   lowercase=False, dtype=np.float32); ng = (1, 2); an = "word"
        else:
            cnt = Counter(w for d in toks for w in set(d)); keep = [w for w, _ in cnt.most_common(K_SKEL)]; ks = set(keep)
            docs = [" ".join(w if w in ks else "_" for w in d) for d in toks]; share = 0.0
            hv = HashingVectorizer(n_features=2 ** 20, analyzer="char_wb", ngram_range=(3, 5), alternate_sign=False, norm=None,
                                   lowercase=False, dtype=np.float32); ng = (3, 5); an = "char_wb"
        del toks
        X = hv.transform(docs); del docs
        tfidf = TfidfTransformer(sublinear_tf=True).fit(X)
        X = tfidf.transform(X).tocsr().astype(np.float32); XT = X.T.tocsr()
        print(lang, tgt, view, "unique texts", len(uq), "masked share", round(share, 3), "nnz", X.nnz, f"prep {time.time() - t0:.0f}s", flush=True)
        y = T[idx][first]
        fold = np.array([zlib.crc32(t.encode()) % 5 for t in uq])
        p = np.zeros(len(uq)); coefs, mus = [], []
        for k in list(range(5)) + [-1]:
            sw = np.sqrt((fold != k).astype(float)).astype(np.float32)
            mu = float(np.average(y, weights=sw ** 2))
            op = LinearOperator(X.shape, matvec=lambda v_, sw=sw: sw * (X @ v_.astype(np.float32)),
                                rmatvec=lambda u_, sw=sw: XT @ (sw * u_.astype(np.float32)), dtype=np.float32)
            b = lsqr(op, sw * (y - mu), damp=1.0, iter_lim=60)[0].astype(np.float32)
            if k >= 0:
                p[fold == k] = mu + X[fold == k] @ b
            coefs.append(b); mus.append(mu)
        h = hits[idx][first]
        print(f"  cross-fitted corr with teacher: all {np.corrcoef(p, y)[0, 1]:.3f}  hits>=3 {np.corrcoef(p[h >= 3], y[h >= 3])[0, 1]:.3f}"
              f"  hits<=2 {np.corrcoef(p[h <= 2], y[h <= 2])[0, 1]:.3f}; {time.time() - t0:.0f}s", flush=True)
        pred[idx] = p[inv]
        np.savez_compressed(f"{OUT}/models/stu_{tgt}_{view}_{lang}.npz", coef_folds=np.stack(coefs[:5]), coef_all=coefs[5],
                            mu_folds=np.array(mus[:5]), mu_all=mus[5], idf=tfidf.idf_.astype(np.float32), kept=np.array(keep),
                            ngram=np.array(ng), view=view, analyzer=an, n_features=2 ** 20)
        del X, XT
    np.save(f"{OUT}/stu_{tgt}_{view}.npy", pred)
    print("done", tgt, view, "NaN", int(np.isnan(pred).sum()))
