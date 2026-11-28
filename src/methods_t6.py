"""T6: a text student trained from scratch by distant supervision: hashed word and character n-grams of the cleaned
text learn the T4c teacher; the student then replaces the source mean as each row's Kelley prior.

**Why.** T4c (exact NRC mean + lexicon-measured corrections + Kelley shrinkage) is silent where the lexicon is
silent: a speech with no NRC word ("Exactement !", "Ah !", "Bravo !") gets the source mean, and a speech with one or
two NRC words is read from those words only. A reader of the speech also uses the other words. T6 learns, from the
speeches the lexicon *does* cover, what the lexicon would say about any word or character sequence, and uses that
where the lexicon has little or nothing to say. Nothing is set by hand for any text: every value comes from a ridge
regression fitted on our own data (no pre-trained model, no external data).

**Student** (per language: ``fr`` = assemblée + sénat, ``en`` = UK + US; Italy keeps T4c):
* input = the cleaned text (``text_clean.clean_for_scoring``: no US speaker prefix, no stage directions), casefolded;
* features = two hashed blocks of ``N_HASH`` columns each (signed hashing, Weinberger et al. 2009):
  word 1-2-grams (letter runs plus ``!`` and ``?`` as tokens) and character 3-5-grams inside word boundaries
  (``char_wb``); each block is divided by its row sum of absolute values, so the prediction is a *mean* of n-gram
  values, the same form as the lexicon mean it learns; plus one indicator column per source;
* target = the teacher's unshrunk mean ``x`` (T4c ``x_v`` / ``x_a``: NRC mean + negation + corrections), one row per
  distinct text with >= 1 NRC word (not a video placeholder);
* sample weight = the teacher's Kelley reliability ``R(n)`` (T4c parameters), so texts the lexicon reads well count more;
* fit = weighted ridge, solved by Jacobi-preconditioned conjugate gradients on the normal equations, all K folds and
  both targets at once;
* **cross-fitting**: fold = CRC32 of the text's letter-only template key mod ``K`` (template variants such as
  "Très bien !" / "Très bien." share a fold). Every row that could be a training row is predicted by the model that
  did *not* see its fold (out-of-fold); rows that can never be training rows (no NRC word, placeholders) get the
  mean of the K fold models. The fold depends on the text alone, so the live check reproduces it exactly.
* coefficients are stored as float16 and the submission is computed with those same rounded coefficients.

**Calibration.** Out of fold, the student is well calibrated for texts of >= 3 words (slope of x on s about 1) but
too extreme for 1-2-word texts (slope 0.5-0.9): a one-word text gets its word's whole coefficient. So
``s_cal = c + b(source, length bin) * (s - c)``, with ``c`` the source centre and ``b`` the weighted out-of-fold
least-squares slope of ``x - c`` on ``s - c`` among texts of the same source and word-count bin (``LEN_BINS``):
``s_cal`` is the student's best linear guess of what the lexicon would say, at that text length.

**Combination.** The teacher keeps exactly its T4c weight ``R(n)`` (T1's Kelley formula); only the prior it is
shrunk toward changes, from the source mean ``mu`` to a student-based prior:

``prior = mu + rho * (1 - c) * (s_cal - mu)``,  ``theta = prior + R(n) * (x - prior)``.

* ``c`` = the organisers' ``nrc_word_coverage`` (share of the speech's words the lexicon reads). The student is the
  lexicon re-learned from other texts, so on the words the lexicon has read it shares the lexicon's own errors and adds
  nothing (see the two rejected designs below); its new information is about the words the lexicon did not read.
  Hence the factor ``1 - c``: the student's weight grows as coverage falls, and is largest where no word is read (``c = 0``).
* ``rho = (r_NRC,Warriner * r_oof)**2``: the student's validity for a human reading, by the correlation chain
  student, lexicon, human. ``r_oof`` is the out-of-fold r of the calibrated
  student with the teacher in the text's language and word-count bin; ``r_NRC,Warriner`` = 0.814 (V) / 0.615 (A).
* Rows without any NRC word: ``theta = prior = mu + rho * (s_cal - mu)``. Placeholders get ``mu``. Arousal then gets T1's
  cue increments, exactly as T4c. Fully covered speeches (``c = 1``) get exactly T4c.

*Rejected design B:* ``theta = s_cal + R(n)(x - s_cal)`` (the calibrated student as the whole prior). Because the
student agrees with the lexicon, this undoes the validity shrinkage on short speeches (their spread back to T0's) and
fails the US procedural gate. *Rejected design A:* Kelley on the residual around the student,
``R_res(n) = 1 - nu*s2_w/(n*Var(x - s | n))``. It came out near 0 for most rows (mean 0.0-0.4 by source), i.e. "the
teacher adds nothing beyond the student". That assumes the student's error is independent of the lexicon's error,
which fails for a *text* student: it learns the lexicon's own word values, errors included, from other texts, so
``x - s`` no longer contains the lexicon's error. The residual tables are still reported as a diagnostic.

Run (after methods_t4c.py; about 10.5 min, peak about 10 GB): ``python src/methods_t6.py``
Parameters: ``$HK_OUT/params/t6_params.json`` + ``$HK_OUT/params/t6_student_{fr,en}_{V,A}.npz`` (the notebook ships
its own copy in ``notebooks/params/``).
"""
from __future__ import annotations

import gc
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import HashingVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import methods_t1 as t1  # noqa: E402
import methods_t4c as t4c  # noqa: E402
import text_clean as tc  # noqa: E402
from hk_utils import ARTIFACTS, track  # noqa: E402
from methods_t0 import PARAMS_DIR  # noqa: E402

STUDENT_LANGS = {"fr": ["assemblee", "senat"], "en": ["uk_commons", "us_congress"]}
N_HASH = 2 ** 18                 # columns per block (word, char); 2 blocks + source indicators
K = 5                            # cross-fitting folds
WORD_PATTERN = r"(?u)[^\W\d_]+|[!?]"
WORD_RANGE = (1, 2)
CHAR_RANGE = (3, 5)
LAMBDA = {"fr": {"V": 0.01, "A": 0.01},   # ridge penalty per language: best fold-0 OOF r on the 10 % sample
          "en": {"V": 0.003, "A": 0.003}}  # (grid 0.003-0.3)
CG_TOL = 5e-4                    # relative residual of the normal equations
CG_MAX_ITER = 300
MAX_TRAIN = 320_000              # distinct training texts per language (all short texts kept, longer ones sampled)
SHORT_HITS = 10                  # texts with <= this many NRC words are always kept for training
LEN_BINS = [1, 2, 3, 4, 6, 11, 21, 51]   # word-count bin edges (lower bounds) for the calibration slopes
MIN_CAL = 200                    # texts per (source, bin) cell, else the language-pooled slope of that bin
COLS = t1.T1_COLS + ["nrc_word_coverage"]
CHUNK = 20_000                   # rows per featurisation / matmul chunk
N_THREADS = 8
SEED = 38

_HW = HashingVectorizer(analyzer="word", token_pattern=WORD_PATTERN, ngram_range=WORD_RANGE, n_features=N_HASH,
                        alternate_sign=True, norm=None, lowercase=True, dtype=np.float32)
_HC = HashingVectorizer(analyzer="char_wb", ngram_range=CHAR_RANGE, n_features=N_HASH, alternate_sign=True,
                        norm=None, lowercase=True, dtype=np.float32)


# ---------------------------------------------------------------------------------------------------------------
# features and folds
# ---------------------------------------------------------------------------------------------------------------
def template_key(text: str) -> str:
    """Letter-only casefolded key: template variants ("Très bien !", "Très bien.") map to one key."""
    return " ".join(tc.WORD_RE.findall(text.casefold()))


def fold_of(raw_texts) -> np.ndarray:
    """Cross-fitting fold of each text: CRC32 of its template key mod K (deterministic, text-only)."""
    return np.fromiter((zlib.crc32(template_key(t).encode("utf-8")) % K for t in raw_texts), dtype=np.int8,
                       count=len(raw_texts))


def _l1_rows(x: sp.csr_matrix) -> sp.csr_matrix:
    """Divide each row by its sum of absolute values (empty rows stay empty)."""
    s = np.asarray(abs(x).sum(axis=1), dtype=np.float32).ravel()
    s[s == 0] = 1.0
    return sp.diags(1.0 / s).astype(np.float32) @ x


def featurize(cleaned: list[str], src_idx: np.ndarray, n_src: int) -> sp.csr_matrix:
    """Hashed word block | hashed char block | source indicators (float32 CSR, 2*N_HASH + n_src columns)."""
    xw = _l1_rows(_HW.transform(cleaned))
    xc = _l1_rows(_HC.transform(cleaned))
    ind = sp.csr_matrix((np.ones(len(cleaned), np.float32), (np.arange(len(cleaned)), src_idx)),
                        shape=(len(cleaned), n_src))
    return sp.hstack([xw, xc, ind], format="csr", dtype=np.float32)


def _feat_job(args):
    return featurize(*args)


def featurize_chunks(cleaned: list[str], src_idx: np.ndarray, n_src: int, workers: int = N_THREADS) -> list:
    """``featurize`` in row chunks, in parallel processes; returns the list of CSR chunks (never concatenated)."""
    jobs = [(cleaned[a:a + CHUNK], src_idx[a:a + CHUNK], n_src) for a in range(0, len(cleaned), CHUNK)]
    if workers <= 1 or len(jobs) == 1:
        return [featurize(*j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(_feat_job, jobs))


# ---------------------------------------------------------------------------------------------------------------
# weighted ridge by block preconditioned conjugate gradients
# ---------------------------------------------------------------------------------------------------------------
def _xp(chunks: list, p: np.ndarray, pool) -> np.ndarray:
    """X @ p for a row-chunked X (threads: scipy releases the GIL in CSR @ dense)."""
    return np.vstack(list(pool.map(lambda c: c @ p, chunks)))


def _xtz(chunks: list, z: np.ndarray, pool=None, chunks_t: list | None = None) -> np.ndarray:
    """X.T @ z for a row-chunked X; with ``chunks_t`` (CSR transposes of the chunks) in parallel threads."""
    starts = np.cumsum([0] + [c.shape[0] for c in chunks])
    if chunks_t is not None and pool is not None:
        parts = pool.map(lambda i: chunks_t[i] @ z[starts[i]:starts[i + 1]], range(len(chunks)))
    else:
        parts = (c.T @ z[starts[i]:starts[i + 1]] for i, c in enumerate(chunks))
    out = None
    for part in parts:
        out = part if out is None else out + part
    return out


def pcg_ridge(chunks: list, y: np.ndarray, w: np.ndarray, lam: np.ndarray, tol: float = CG_TOL,
              max_iter: int = CG_MAX_ITER, verbose: bool = True, transpose: bool = True) -> tuple[np.ndarray, dict]:
    """Solve (X'W_mX + lam_m I) b_m = X'W_m y_m for every column m at once (Jacobi-preconditioned CG).

    ``y``, ``w``: (n, M); ``lam``: (M,). Converged columns are frozen. Returns b (d, M, float32) and a report.
    """
    y = y.astype(np.float32)
    w = w.astype(np.float32)
    lam = np.asarray(lam, np.float64)
    rhs = _xtz(chunks, w * y).astype(np.float64)
    diag, a = np.zeros_like(rhs), 0
    for c in chunks:                                   # one squared chunk at a time (no full copy of X)
        diag += (c.multiply(c).T @ w[a:a + c.shape[0]]).astype(np.float64)
        a += c.shape[0]
    diag += lam
    b = np.zeros_like(rhs)
    r = rhs.copy()
    z = r / diag
    p = z.copy()
    rz = np.sum(r * z, axis=0)
    norm_rhs = np.linalg.norm(rhs, axis=0)
    active = np.ones(rhs.shape[1], bool)
    hist = []
    t0 = time.time()
    chunks_t = [c.T.tocsr() for c in chunks] if transpose else None   # 2x memory, ~4x faster X'z
    with ThreadPoolExecutor(N_THREADS) as pool:
        for it in range(1, max_iter + 1):
            q = _xtz(chunks, w * _xp(chunks, p.astype(np.float32), pool), pool, chunks_t).astype(np.float64) \
                + lam * p
            alpha = np.where(active, rz / np.maximum(np.sum(p * q, axis=0), 1e-300), 0.0)
            b += alpha * p
            r -= alpha * q
            res = np.linalg.norm(r, axis=0) / norm_rhs
            active &= res > tol
            if it % 25 == 0 or not active.any():
                hist.append((it, float(res.max())))
                if verbose:
                    print(f"  cg it {it}: max rel residual {res.max():.2e}, active {int(active.sum())}, "
                          f"{time.time() - t0:.0f} s", flush=True)
            if not active.any():
                break
            z = r / diag
            rz_new = np.sum(r * z, axis=0)
            p = np.where(active, z + (rz_new / np.maximum(rz, 1e-300)) * p, p)
            rz = rz_new
    return b.astype(np.float32), {"iterations": it, "final_max_rel_residual": float(res.max()),
                                  "seconds": round(time.time() - t0, 1), "history": hist}


def predict_chunks(chunks: list, b: np.ndarray) -> np.ndarray:
    """X @ b for row-chunked X (b: d x M), returned as (n, M) float64."""
    with ThreadPoolExecutor(N_THREADS) as pool:
        return _xp(chunks, b.astype(np.float32), pool).astype(np.float64)


def pick_fold(pred: np.ndarray, fold: np.ndarray, oof_row: np.ndarray) -> np.ndarray:
    """Per row: the column of its own fold (out-of-fold) if ``oof_row``, else the mean of the K fold columns."""
    own = pred[np.arange(len(pred)), fold.astype(np.int64)]
    return np.where(oof_row, own, pred.mean(axis=1))


# ---------------------------------------------------------------------------------------------------------------
# combination (Kelley on the residual around the student)
# ---------------------------------------------------------------------------------------------------------------
def n_words(cleaned) -> np.ndarray:
    """Word tokens (letter runs) of each cleaned text: the length variable of the calibration."""
    return np.fromiter((len(tc.WORD_RE.findall(t)) for t in cleaned), dtype=np.int64, count=len(cleaned))


def len_bin(nw: np.ndarray) -> np.ndarray:
    """Index of the calibration bin (texts with 0 words share the 1-word bin)."""
    return np.searchsorted(np.asarray(LEN_BINS), np.maximum(nw, 1), side="right") - 1


def fit_calibration(x: np.ndarray, s: np.ndarray, w: np.ndarray, src: np.ndarray, nbin: np.ndarray, centre: dict,
                    mask: np.ndarray, ax: str) -> dict:
    """Slope b of (x - c) on (s - c) through the centre, weighted, per source x length bin (out-of-fold rows)."""
    c = np.array([centre[q][ax] for q in src])
    ds, dx = s - c, x - c

    def slope(m):
        den = float(np.sum(w[m] * ds[m] ** 2))
        return float(np.sum(w[m] * ds[m] * dx[m]) / den) if den > 0 else 1.0

    out = {}
    for q in centre:
        bs = []
        for k in range(len(LEN_BINS)):
            m = mask & (src == q) & (nbin == k)
            if m.sum() < MIN_CAL:
                m = mask & (nbin == k)               # pooled over the language's sources
            bs.append(round(slope(m), 6) if m.sum() >= MIN_CAL else 1.0)
        out[q] = bs
    return out


def calibrate(s: np.ndarray, src: np.ndarray, nbin: np.ndarray, centre: dict, slopes: dict, ax: str) -> np.ndarray:
    """s_cal = c + b(source, bin) (s - c)."""
    c = np.array([centre[q][ax] for q in src])
    b = np.array([slopes[q][k] for q, k in zip(src, nbin)])
    return c + b * (s - c)


def combine(x: np.ndarray, prior: np.ndarray, n: np.ndarray, src: np.ndarray, kelley: dict,
            ax: str) -> tuple[np.ndarray, np.ndarray]:
    """theta = prior + R(n)(x - prior) with T4c's Kelley R(n); R = 0 where x is missing (no NRC word)."""
    theta, rel = prior.copy(), np.zeros(len(prior))
    for sname in np.unique(src):
        q = kelley[sname][ax]
        m = src == sname
        r = t1.reliability(n[m], q["s2w"], q["table"], t1.NU[ax])
        xx = x[m]
        r = np.where(np.isfinite(xx), r, 0.0)
        theta[m] = prior[m] + r * (np.nan_to_num(xx) - prior[m])
        rel[m] = r
    return theta, rel


def residual_reliability(x, s, n, src, fit, kelley, ax) -> dict:
    """Diagnostic only: mean Kelley reliability on the residual around the raw student (the rejected design)."""
    out = {}
    for sname in np.unique(src[fit]):
        m = fit & (src == sname)
        table = t1.variance_table(x - s, n, m)
        out[sname] = float(np.mean(t1.reliability(n[m], kelley[sname][ax]["s2w"], table, t1.NU[ax])))
    return out


def teacher_weights(n: np.ndarray, src: np.ndarray, kelley: dict, ax: str) -> np.ndarray:
    """The teacher's Kelley reliability R(n) (T4c parameters): the sample weight of each training text."""
    r = np.zeros(len(n))
    for sname, q in kelley.items():
        m = src == sname
        if m.any():
            r[m] = t1.reliability(n[m], q[ax]["s2w"], q[ax]["table"], t1.NU[ax])
    return r


# ---------------------------------------------------------------------------------------------------------------
# parameters
# ---------------------------------------------------------------------------------------------------------------
def save_student(lang: str, b: np.ndarray, centre: dict) -> None:
    """Fold coefficients as float16, one file per target (V columns 0..K-1, A columns K..2K-1)."""
    for j, ax in enumerate(("V", "A")):
        np.savez_compressed(PARAMS_DIR / f"t6_student_{lang}_{ax}.npz",
                            b=b[:, j * K:(j + 1) * K].astype(np.float16),
                            centre=np.array([centre[s][ax] for s in STUDENT_LANGS[lang]], np.float64))


def load_student(lang: str) -> tuple[np.ndarray, dict]:
    """(d, 2K) float32 coefficients (V folds then A folds) and the per-source centring means."""
    bs, centre = [], {s: {} for s in STUDENT_LANGS[lang]}
    for ax in ("V", "A"):
        z = np.load(PARAMS_DIR / f"t6_student_{lang}_{ax}.npz")
        bs.append(z["b"].astype(np.float32))
        for s, c in zip(STUDENT_LANGS[lang], z["centre"]):
            centre[s][ax] = float(c)
    return np.hstack(bs), centre


def student_predict(cleaned: list[str], src: np.ndarray, fold: np.ndarray, oof_row: np.ndarray, lang: str,
                    b: np.ndarray, centre: dict, workers: int = 1) -> dict:
    """Student V / A for rows of one language from (rounded) coefficients."""
    sources = STUDENT_LANGS[lang]
    idx = pd.Series(src).map({s: i for i, s in enumerate(sources)}).to_numpy()
    chunks = featurize_chunks(cleaned, idx, len(sources), workers)
    pred = predict_chunks(chunks, b)
    out = {}
    for j, ax in enumerate(("V", "A")):
        cen = np.array([centre[s][ax] for s in sources])[idx]
        out[ax] = pick_fold(pred[:, j * K:(j + 1) * K], fold, oof_row) + cen
    return out


# ---------------------------------------------------------------------------------------------------------------
# rows to T6 scores (used by the full run and the live check)
# ---------------------------------------------------------------------------------------------------------------
def finish_rows(df: pd.DataFrame, xv: np.ndarray, xa: np.ndarray, n: np.ndarray, s_v: np.ndarray, s_a: np.ndarray,
                nw: np.ndarray, lp: dict, kelley: dict) -> dict:
    """Calibrate the student, build the coverage- and validity-weighted prior, combine with the teacher (T4c weights);
    placeholders get the source mean; arousal + T1 cues."""
    src = df["source"].to_numpy()
    nbin = len_bin(nw)
    cov = np.clip(df["nrc_word_coverage"].to_numpy(np.float64), 0.0, 1.0)
    out = {"s_v": s_v, "s_a": s_a}
    ph = tc.is_placeholder(df["clean_text"].fillna(""))
    for ax, s, x, name in (("V", s_v, xv, "valence"), ("A", s_a, xa, "arousal")):
        cal = calibrate(s, src, nbin, lp["centre"], lp["slopes"][ax], ax)
        mu = np.array([kelley[q][ax]["mu"] for q in src])
        rho = np.asarray(lp["rho"][ax])[nbin]
        prior = mu + rho * (1.0 - cov) * (cal - mu)
        theta, rel = combine(x, prior, n, src, kelley, ax)
        out[name] = np.where(ph, mu, theta)
        out[f"rel_{ax.lower()}"] = np.where(ph, 0.0, rel)
        out[f"scal_{ax.lower()}"] = cal
        out[f"prior_{ax.lower()}"] = np.where(ph, mu, prior)
    out["arousal"] = out["arousal"] + t1.cue_increment(df)
    return out


def student_rows(df: pd.DataFrame, cleaned: pd.Series, x: dict, lang: str, b: np.ndarray, centre: dict,
                 workers: int = 1) -> tuple[np.ndarray, np.ndarray]:
    """Student V / A for rows of one language: own-fold model for possible training rows, fold mean otherwise."""
    n = x["n"]
    ph = tc.is_placeholder(df["clean_text"].fillna(""))
    cond = (n >= 1) & np.isfinite(x["V"]) & np.isfinite(x["A"]) & ~ph
    fold = fold_of(df["clean_text"].fillna("").to_numpy())
    s = student_predict(cleaned.tolist(), df["source"].to_numpy(), fold, cond, lang, b, centre, workers)
    return s["V"], s["A"]


def t4c_parts(df: pd.DataFrame, tparams: dict, raw: pd.DataFrame | None = None) -> tuple[dict, dict, pd.Series]:
    """T4c's unshrunk means x, its final scores, and the cleaned text (rescoring computed once)."""
    import methods_t4a as t4a

    langs = df["source"].map(tc.LANG)
    cleaned = tc.clean_for_scoring(df["clean_text"].fillna(""), df["source"], df["year"])
    lex = t4a.load_lexicons()
    if raw is None:
        raw = t4a.rescore(cleaned, langs, lex)
    rep = t4c.reproduction(df["clean_text"], langs, lex)
    x = t4c.delta_means(df, raw, rep)
    base = t4c.finish(df, x, tparams["kelley"], tparams.get("r_fill"))
    return x, base, cleaned


# ---------------------------------------------------------------------------------------------------------------
# live-check entry point
# ---------------------------------------------------------------------------------------------------------------
def score(df: pd.DataFrame, params: dict) -> dict:
    """T6 for arbitrary rows from saved parameters (T4c teacher + student coefficients + residual tables)."""
    tparams = json.loads((PARAMS_DIR / "t4c_params.json").read_text())
    x, base, cleaned = t4c_parts(df, tparams)
    src = df["source"].to_numpy()
    out = {"valence": np.asarray(base["valence"], np.float64).copy(),
           "arousal": np.asarray(base["arousal"], np.float64).copy(),
           "s_v": np.full(len(df), np.nan), "s_a": np.full(len(df), np.nan)}
    for lang, sources in STUDENT_LANGS.items():
        m = np.isin(src, sources)
        if not m.any():
            continue
        b, centre = load_student(lang)
        dl = df[m]
        xl = {k: x[k][m] for k in ("V", "A", "n")}
        s_v, s_a = student_rows(dl, cleaned[m], xl, lang, b, centre)
        res = finish_rows(dl, xl["V"], xl["A"], xl["n"], s_v, s_a, n_words(cleaned[m].tolist()),
                          params["languages"][lang], tparams["kelley"])
        for k in ("valence", "arousal", "s_v", "s_a"):
            out[k][m] = res[k]
    return out


def fit_and_save():
    """Use ``main``."""
    raise NotImplementedError("run src/methods_t6.py directly")


# ---------------------------------------------------------------------------------------------------------------
# full run
# ---------------------------------------------------------------------------------------------------------------
def oof_report(x: np.ndarray, s: np.ndarray, w: np.ndarray, n: np.ndarray, src: np.ndarray, mask: np.ndarray) -> dict:
    """Out-of-fold agreement of student and teacher: Pearson r (unweighted, weighted) per source and n-bin."""
    def r_of(m):
        if m.sum() < 30:
            return None
        rw = np.cov(x[m], s[m], aweights=np.maximum(w[m], 1e-9))
        return {"N": int(m.sum()), "r": round(float(np.corrcoef(x[m], s[m])[0, 1]), 4),
                "r_weighted": round(float(rw[0, 1] / np.sqrt(rw[0, 0] * rw[1, 1])), 4)}
    out = {"all": r_of(mask)}
    for sname in np.unique(src[mask]):
        out[sname] = r_of(mask & (src == sname))
    for lo, hi in ((1, 1), (2, 3), (4, 10), (11, 30), (31, 10 ** 6)):
        out[f"n{lo}-{hi}"] = r_of(mask & (n >= lo) & (n <= hi))
    return out


def fit_language(lang: str, rows: pd.DataFrame, cleaned: pd.Series, x: dict, kelley: dict, report: dict,
                 reuse: bool = False) -> dict:
    """Fit the K fold students of one language on distinct texts; return per-row student values + parameters."""
    sources = STUDENT_LANGS[lang]
    key = rows["source"].astype(str) + "\x00" + rows["clean_text"].fillna("") + "\x00" + cleaned
    codes, _ = pd.factorize(key)
    _, first = np.unique(codes, return_index=True)          # first row of each distinct text (code order)
    d = rows.iloc[first].reset_index(drop=True)
    d_clean = cleaned.iloc[first].tolist()
    src = d["source"].to_numpy()
    src_idx = d["source"].map({q: i for i, q in enumerate(sources)}).to_numpy()
    n = x["n"][first]
    xv, xa = x["V"][first], x["A"][first]
    ph = tc.is_placeholder(d["clean_text"].fillna(""))
    cond = (n >= 1) & np.isfinite(xv) & np.isfinite(xa) & ~ph
    fold = fold_of(d["clean_text"].fillna("").to_numpy())
    wv = teacher_weights(n, src, kelley, "V") * cond
    wa = teacher_weights(n, src, kelley, "A") * cond
    rng = np.random.default_rng(SEED)
    short = cond & (n <= SHORT_HITS)
    longer = cond & ~short
    room = max(MAX_TRAIN - int(short.sum()), 0)
    p_long = min(1.0, room / max(int(longer.sum()), 1))
    u = rng.random(len(d))
    train = short | (longer & (u < p_long))
    if short.sum() > MAX_TRAIN:
        train = cond & (u < MAX_TRAIN / cond.sum())
    rep = {"rows": int(len(rows)), "distinct_texts": int(len(d)), "eligible_texts": int(cond.sum()),
           "short_texts": int(short.sum()), "train_texts": int(train.sum()), "p_long": round(p_long, 4)}
    centre = {}
    for q in sources:
        m = train & (src == q)
        centre[q] = {"V": float(np.average(xv[m], weights=wv[m])), "A": float(np.average(xa[m], weights=wa[m]))}
    if reuse:      # the saved fold coefficients of an earlier run of this same fit (deterministic): skip the solve
        b, saved = load_student(lang)
        assert all(abs(saved[q][ax] - centre[q][ax]) < 1e-12 for q in sources for ax in ("V", "A"))
        rep["reused_saved_students"] = True
    else:
        b = fit_students(lang, d_clean, src_idx, sources, train, fold, xv, xa, wv, wa, centre, rep)
    return finish_language(lang, rows, cleaned, x, kelley, report, rep, d, d_clean, codes, src, src_idx, n, xv, xa,
                           ph, cond, fold, wv, wa, train, centre, b)


def fit_students(lang, d_clean, src_idx, sources, train, fold, xv, xa, wv, wa, centre, rep) -> np.ndarray:
    """Featurise the training texts and solve the 2K weighted ridge systems; save and return rounded coefficients."""
    src_names = np.asarray(sources)[src_idx]
    cen_v = np.array([centre[q]["V"] for q in src_names])
    cen_a = np.array([centre[q]["A"] for q in src_names])
    tr = np.flatnonzero(train)
    with track(f"T6 {lang} featurise train") as st:
        chunks = featurize_chunks([d_clean[i] for i in tr], src_idx[tr], len(sources))
    rep["featurise_train_s"] = round(st["runtime_s"], 1)
    rep["train_nnz_per_text"] = round(sum(c.nnz for c in chunks) / len(tr), 1)
    yv, ya = (xv - cen_v)[tr], (xa - cen_a)[tr]
    y = np.column_stack([yv] * K + [ya] * K)
    w = np.column_stack([wv[tr] * (fold[tr] != k) for k in range(K)] + [wa[tr] * (fold[tr] != k) for k in range(K)])
    lam = np.array([LAMBDA[lang]["V"]] * K + [LAMBDA[lang]["A"]] * K)
    with track(f"T6 {lang} ridge") as st:
        b, cg = pcg_ridge(chunks, y, w, lam)
    rep["cg"] = cg
    rep["ridge_s"] = round(st["runtime_s"], 1)
    rep["ridge_peak_rss_mb"] = round(st["peak_rss_mb"])
    del chunks, y, w
    gc.collect()
    b = b.astype(np.float16).astype(np.float32)             # the rounded coefficients ARE the model
    save_student(lang, b, centre)
    return b


def finish_language(lang, rows, cleaned, x, kelley, report, rep, d, d_clean, codes, src, src_idx, n, xv, xa, ph,
                    cond, fold, wv, wa, train, centre, b) -> dict:
    """Predict every distinct text, report out-of-fold agreement, fit the calibration, map back to rows."""
    sources = STUDENT_LANGS[lang]
    cen_v = np.array([centre[q]["V"] for q in src])
    cen_a = np.array([centre[q]["A"] for q in src])
    pred = np.empty((len(d), 2 * K))
    with track(f"T6 {lang} predict distinct") as st:
        for a in range(0, len(d), 100_000):
            ch = featurize_chunks(d_clean[a:a + 100_000], src_idx[a:a + 100_000], len(sources))
            pred[a:a + 100_000] = predict_chunks(ch, b)
            del ch
    rep["predict_s"] = round(st["runtime_s"], 1)
    s_v = pick_fold(pred[:, :K], fold, cond) + cen_v
    s_a = pick_fold(pred[:, K:], fold, cond) + cen_a
    held = cond & ~train
    rep["oof_V"] = oof_report(xv, s_v, wv, n, src, cond)
    rep["oof_A"] = oof_report(xa, s_a, wa, n, src, cond)
    rep["oof_V_never_trained"] = oof_report(xv, s_v, wv, n, src, held)
    rep["oof_A_never_trained"] = oof_report(xa, s_a, wa, n, src, held)
    rep["student_sd_no_hit"] = {"V": float(np.std(s_v[~cond & ~ph])) if (~cond & ~ph).any() else None,
                                "A": float(np.std(s_a[~cond & ~ph])) if (~cond & ~ph).any() else None}
    nw = n_words(d_clean)
    nbin = len_bin(nw)
    slopes = {"V": fit_calibration(xv, s_v, wv, src, nbin, centre, cond, "V"),
              "A": fit_calibration(xa, s_a, wa, src, nbin, centre, cond, "A")}
    cal_v = calibrate(s_v, src, nbin, centre, slopes["V"], "V")
    cal_a = calibrate(s_a, src, nbin, centre, slopes["A"], "A")
    rho = {}
    for ax, xx, cc in (("V", xv, cal_v), ("A", xa, cal_a)):
        rr = []
        for k in range(len(LEN_BINS)):
            m = cond & (nbin == k)
            r_oof = float(np.corrcoef(xx[m], cc[m])[0, 1]) if m.sum() >= MIN_CAL else float(np.corrcoef(xx[cond], cc[cond])[0, 1])
            rr.append(round((t1.R_NRC_WARRINER[ax] * max(r_oof, 0.0)) ** 2, 6))
        rho[ax] = rr
    lp = {"centre": centre, "slopes": slopes, "rho": rho, "LEN_BINS": LEN_BINS}
    rep["oof_V_calibrated"] = oof_report(xv, cal_v, wv, n, src, cond)
    rep["oof_A_calibrated"] = oof_report(xa, cal_a, wa, n, src, cond)
    rep["oof_r_by_words"] = {
        f"{LEN_BINS[k]}+w" if k == len(LEN_BINS) - 1 else f"{LEN_BINS[k]}-{LEN_BINS[k + 1] - 1}w":
        {"N": int((cond & (nbin == k)).sum()),
         "r_V": round(float(np.corrcoef(xv[cond & (nbin == k)], s_v[cond & (nbin == k)])[0, 1]), 4),
         "r_A": round(float(np.corrcoef(xa[cond & (nbin == k)], s_a[cond & (nbin == k)])[0, 1]), 4)}
        for k in range(len(LEN_BINS)) if (cond & (nbin == k)).sum() >= 30}
    rep["no_hit_texts_by_words"] = {int(k): int(((~cond) & ~ph & (nbin == k)).sum()) for k in range(len(LEN_BINS))}
    rep["rejected_residual_kelley_mean_R"] = {"V": residual_reliability(xv, s_v, n, src, cond, kelley, "V"),
                                             "A": residual_reliability(xa, s_a, n, src, cond, kelley, "A")}
    report[lang] = rep
    # per row: own fold for rows that could be training rows (their own x), fold mean otherwise
    n_r = x["n"]
    ph_r = tc.is_placeholder(rows["clean_text"].fillna(""))
    cond_r = (n_r >= 1) & np.isfinite(x["V"]) & np.isfinite(x["A"]) & ~ph_r
    fold_r = fold[codes]
    pr = pred[codes]
    src_r = rows["source"].to_numpy()
    sv_r = pick_fold(pr[:, :K], fold_r, cond_r) + np.array([centre[q]["V"] for q in src_r])
    sa_r = pick_fold(pr[:, K:], fold_r, cond_r) + np.array([centre[q]["A"] for q in src_r])
    return {"s_v": sv_r, "s_a": sa_r, "params": lp, "n_words": nw[codes]}


def main(reuse: bool = False) -> None:
    """T6: T4c teacher (cached rescoring), K-fold text students (fr, en), Kelley combination, scores_T6.parquet."""
    import methods_t4a as t4a

    report = {"started": time.strftime("%Y-%m-%d %H:%M"),
              "constants": {"N_HASH": N_HASH, "K": K, "WORD_PATTERN": WORD_PATTERN, "WORD_RANGE": WORD_RANGE,
                            "CHAR_RANGE": CHAR_RANGE, "LAMBDA": LAMBDA, "CG_TOL": CG_TOL, "MAX_TRAIN": MAX_TRAIN,
                            "SHORT_HITS": SHORT_HITS, "SEED": SEED}}
    tparams = json.loads((PARAMS_DIR / "t4c_params.json").read_text())
    kelley = tparams["kelley"]
    with track("T6 total") as st_all:
        frames, xs, bases, cleans = {}, {}, {}, {}
        for split in ("train", "test", "italy"):
            df = t4a.load_with_text(split, COLS)
            raw = pd.read_parquet(ARTIFACTS / f"t4a_raw_{split}.parquet")
            assert (raw["id"].to_numpy() == df["id"].astype(str).to_numpy()).all()
            x, base, cleaned = t4c_parts(df, tparams, raw.drop(columns=["id"]))
            frames[split], xs[split], bases[split], cleans[split] = df, x, base, cleaned
            del raw
        out = {s_: {"valence": np.asarray(bases[s_]["valence"], np.float64).copy(),
                    "arousal": np.asarray(bases[s_]["arousal"], np.float64).copy(),
                    "rel_v": np.asarray(bases[s_]["rel_v"], np.float64).copy(),
                    "rel_a": np.asarray(bases[s_]["rel_a"], np.float64).copy(),
                    "s_v": np.full(len(frames[s_]), np.nan), "s_a": np.full(len(frames[s_]), np.nan),
                    "scal_v": np.full(len(frames[s_]), np.nan), "scal_a": np.full(len(frames[s_]), np.nan),
                    "prior_v": np.full(len(frames[s_]), np.nan), "prior_a": np.full(len(frames[s_]), np.nan)}
               for s_ in frames}
        params = {"languages": {}, "constants": report["constants"]}
        for lang, sources in STUDENT_LANGS.items():
            masks = {s_: frames[s_]["source"].isin(sources).to_numpy() for s_ in ("train", "test")}
            rows = pd.concat([frames[s_][masks[s_]] for s_ in ("train", "test")], ignore_index=True)
            cleaned = pd.concat([cleans[s_][masks[s_]] for s_ in ("train", "test")], ignore_index=True)
            x = {k: np.concatenate([xs[s_][k][masks[s_]] for s_ in ("train", "test")]) for k in ("V", "A", "n")}
            with track(f"T6 {lang}") as st:
                fit = fit_language(lang, rows, cleaned, x, kelley, report, reuse)
            report[lang]["runtime_s"] = round(st["runtime_s"], 1)
            params["languages"][lang] = fit["params"]
            res = finish_rows(rows, x["V"], x["A"], x["n"], fit["s_v"], fit["s_a"], fit["n_words"], fit["params"],
                              kelley)
            a = 0
            for s_ in ("train", "test"):
                k = int(masks[s_].sum())
                for col in ("valence", "arousal", "rel_v", "rel_a", "s_v", "s_a", "scal_v", "scal_a", "prior_v",
                            "prior_a"):
                    out[s_][col][masks[s_]] = res[col][a:a + k]
                a += k
            del rows, cleaned, x, fit, res
            gc.collect()
        (PARAMS_DIR / "t6_params.json").write_text(json.dumps(params, indent=1))
        parts = []
        for s_ in ("train", "test", "italy"):
            df = frames[s_]
            sc = pd.DataFrame({"id": df["id"].astype(str).to_numpy(), "split": s_, "source": df["source"].to_numpy(),
                               "year": df["year"].to_numpy()})
            for k, v in out[s_].items():
                sc[k] = np.asarray(v, dtype=np.float32)
            sc["x_v"] = np.asarray(xs[s_]["V"], np.float32)
            sc["x_a"] = np.asarray(xs[s_]["A"], np.float32)
            sc["t4c_v"] = np.asarray(bases[s_]["valence"], np.float32)
            sc["t4c_a"] = np.asarray(bases[s_]["arousal"], np.float32)
            parts.append(sc)
        scores = pd.concat(parts, ignore_index=True)
        scores.to_parquet(ARTIFACTS / "scores_T6.parquet", index=False)
        report["scores_nonfinite"] = int((~np.isfinite(scores[["valence", "arousal"]].to_numpy())).sum())
        t = scores[scores["split"] == "test"]
        report["test_r_with_T4c"] = {"V": float(np.corrcoef(t["valence"], t["t4c_v"])[0, 1]),
                                     "A": float(np.corrcoef(t["arousal"], t["t4c_a"])[0, 1])}
        report["mean_reliability_test"] = {q: [float(g["rel_v"].mean()), float(g["rel_a"].mean())]
                                           for q, g in t.groupby("source")}
    report.update(runtime_s=round(st_all["runtime_s"], 1), cpu_s=round(st_all["cpu_s"], 1),
                  peak_rss_mb=round(st_all["peak_rss_mb"]), energy_wh_green_algorithms=round(st_all["energy_wh"], 4))
    (ARTIFACTS / "run_T6.json").write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({k: v for k, v in report.items() if k not in ("fr", "en")}, indent=1, default=str))


if __name__ == "__main__":
    main(reuse="--reuse-students" in sys.argv)
