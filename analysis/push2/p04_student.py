"""Text students trained from scratch on the test speeches (no labels): hashed TF-IDF n-grams -> ridge (LSQR) on our
own F3 score as teacher, per language, 5 folds by crc32(text) % 5 (a row is predicted by a model that never saw its
text) + one fit on every text (kept for completeness). Same machinery as analysis/valence/v02_text_student.py.
Teacher = F3 <target>, z per language, standardised inside (language x NRC-hit-count) cells (the "Fbc" teacher), unit
weights.
  view skel : the K = 150 most frequent tokens of the language kept, every other token "_", 1-3-grams (= V_S recipe)
  view full : every token kept, 1-2-grams
Usage: p04_student.py <V|A> <skel|full>  -> shared/artifacts/push2/stu_<T>_<view>.npy (template order) and
       shared/artifacts/push2/models/stu_<T>_<view>_<lang>.npz"""
import os, sys, re, time, zlib
from collections import Counter
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from scipy.sparse.linalg import lsqr, LinearOperator
from p01_span import HK, CACHE, SUB, COL, frame, zlang

tgt, view = sys.argv[1], sys.argv[2]
OUT = f"{HK}/shared/artifacts/push2"; os.makedirs(f"{OUT}/models", exist_ok=True)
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
    if view == "skel":
        cnt = Counter(w for d in toks for w in set(d)); keep = [w for w, _ in cnt.most_common(K_SKEL)]; ks = set(keep)
        docs = [" ".join(w if w in ks else "_" for w in d) for d in toks]; ng = (1, 3)
    else:
        keep = []; docs = [" ".join(d) for d in toks]; ng = (1, 2)
    del toks
    X = HashingVectorizer(n_features=2 ** 20, ngram_range=ng, alternate_sign=False, norm=None, token_pattern=r"\S+",
                          lowercase=False, dtype=np.float32).transform(docs)
    del docs
    tfidf = TfidfTransformer(sublinear_tf=True).fit(X)
    X = tfidf.transform(X).tocsr().astype(np.float32); XT = X.T.tocsr()
    print(lang, tgt, view, "unique texts", len(uq), "nnz", X.nnz, f"prep {time.time() - t0:.0f}s", flush=True)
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
                        ngram=np.array(ng), view=view, n_features=2 ** 20)
    del X, XT
np.save(f"{OUT}/stu_{tgt}_{view}.npy", pred)
print("done", tgt, view, "NaN", int(np.isnan(pred).sum()))
