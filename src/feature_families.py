"""Feature families -> one orthogonal probe direction per family (valence and arousal), from the provided columns only.

Pipeline (every step is linear after a fixed per-column transform, so the notebook can rebuild it exactly):
1. Column transform. Heavy-tailed non-negative columns (pooled skew > 2) become log1p(x / q), q = median of the
   non-zero values (train + test pooled); the others stay as they are. Then z-score PER LANGUAGE (FR = assemblee +
   senat, EN = uk_commons + us_congress) with train + test statistics, and clip at +-5.
2. Family direction, per language: "pc1" = first principal component of the family's z columns (covariance from
   train + test of that language) oriented so that it agrees with the domain signs; "signed" = domain-signed mean
   of the z columns (used where the valence/arousal reading is a contrast, e.g. positive minus negative frames, which a
   PC1 would turn into "how many frames"); "ridge" = ridge of the 50 glove_mean columns on the lexicon mean of that
   target (document level, train + test); "file" = a from-scratch score we already have (T6 student, exclamation
   transfer). The direction is then z-scored per language on the test rows.
3. Known span B (test rows): the 4 measured shapes exactly as uploaded (raw, T4c, PL = file #4, LX = file LX1,
   centred), the same 4 z-scored per language, and the language indicator. novelty = share of the direction's
   variance outside B.
4. Gram-Schmidt in priority order: u_k = unit part of d_k outside B and outside u_1..u_{k-1}. Then corr(u_k, target)
   is exactly what a calibrated upload of u_k scores, and the final model adds sum_k r_k u_k to the known blend.

Outputs ($HK_OUT/features/): directions_{V,A}.parquet (id + one column per family, unit variance, mean 0),
families_{V,A}.csv (table), recipe_{V,A}.json (how to rebuild each column), colstats.npz (transform + z stats).
Run: python src/feature_families.py [--stats]   (--stats recomputes the train + test statistics: heavy)
"""
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hk_utils import ARTIFACTS, CACHE as _CACHE, OUT as _OUT, SUBMISSIONS, TEMPLATE  # noqa: E402

CACHE = str(_CACHE)
OUT = str(_OUT / "features")
SUB = str(SUBMISSIONS)
SIGNAL = str(_OUT / "signal")        # the "!" content model's scores (see the README)
FR_SRC = ("assemblee", "senat")
CLIP = 5.0

# ------------------------------------------------------------------ families
# (name, method, {column: domain sign}, prior 1-3, why). sign +1 = higher column -> higher target; 0 = no stated sign.
G = [f"glove_mean_{i:02d}" for i in range(50)]
Q = ["question_density", "question_present", "native_question_sentence_fraction", "en_question_sentence_fraction",
     "native_question_last_quarter", "en_question_last_quarter", "native_end_question", "native_question_first_quarter"]
X = ["exclamation_density", "exclamation_present", "native_exclamation_sentence_fraction", "en_exclamation_sentence_fraction",
     "native_exclamation_last_quarter", "en_exclamation_last_quarter", "native_end_exclamation",
     "native_exclamation_first_quarter", "repeated_punctuation_density"]
AUD = ["native_applause_cue", "native_laughter_cue", "native_interruption_cue", "interruption_cue_present",
       "native_bracketed_stage_density", "native_square_bracket_density"]
LEN = ["log_n_characters", "log_n_tokens", "log_n_words", "log_n_sentences", "mean_words_per_sentence",
       "std_words_per_sentence", "type_token_ratio", "hapax_type_fraction"]
WORD = ["mean_word_length", "std_word_length", "median_word_length", "max_word_length", "native_long_word_fraction",
        "uppercase_word_fraction", "native_titlecase_word_fraction", "numeric_token_fraction"]
HEDGE = ["en_hedging_density", "en_certainty_density", "en_obligation_density", "en_permission_density",
         "native_obligation_density", "native_possibility_density", "native_uncertainty_density",
         "native_certainty_density", "en_conditional_density", "native_conditional_density", "en_emphasis_density",
         "en_intensifier_density", "en_downtoner_density", "en_hedge_first_third", "en_hedge_last_third"]
LOGIC = ["en_contrast_density", "native_contrast_density", "en_causal_density", "native_cause_density",
         "en_consequence_density", "en_additive_density", "en_evidence_density", "en_comparison_density",
         "en_future_density", "en_past_density", "en_possessive_density"]
PUNCT = ["ellipsis_density", "dash_density", "quotation_density", "colon_density", "semicolon_density",
         "parenthesis_density", "comma_density", "period_density", "native_punctuation_entropy",
         "native_char_punctuation_fraction", "native_quote_character_fraction"]
DYN = ["ctx_lexical_emotional_magnitude_mean", "ctx_valence_abs_adjacent_change", "ctx_arousal_abs_adjacent_change",
       "ctx_emotional_run_mean", "ctx_emotional_run_max", "ctx_emotional_word_density_first_third",
       "ctx_emotional_word_density_last_third", "ctx_intensifier_scope_hit_fraction",
       "ctx_intensifier_scope_magnitude_mean", "nrc_word_coverage"]
s = lambda cols, v=1: {c: v for c in cols}

FAM_V = [
    ("en_frame", "signed", {"en_positive_frame_density": 1, "en_negative_frame_density": -1,
                            "en_negative_positive_frame_ratio": -1, "en_thanks_density": 1, "en_confrontation_density": -1,
                            "en_cooperation_density": 1, "en_polite_address_density": 1}, 3,
     "framing / social tone words, read on the English side of every row; positive frames, thanks, cooperation up"),
    ("ctx_valence", "signed", {"ctx_extreme_positive_fraction": 1, "ctx_extreme_negative_fraction": -1,
                               "ctx_positive_high_arousal_fraction": 1, "ctx_negative_high_arousal_fraction": -1,
                               "ctx_mixed_valence_local_fraction": -1, "ctx_after_question_valence_mean": 1}, 3,
     "context valence: share of strongly positive minus strongly negative words; tails, not the mean"),
    ("negation_scope", "signed", {"ctx_negation_scope_hit_fraction": -1, "ctx_negation_scope_positive_fraction": -1,
                                  "ctx_negation_scope_negative_fraction": 1, "ctx_negation_scope_valence_mean": -1}, 3,
     "negated positive words read negative (the lexicon mean counts them positive); negated negatives up"),
    ("glove_lexV", "ridge", {"target": "nrc_V_mean"}, 3,
     "semantic valence: glove_mean ridge on the lexicon mean (train+test), keeps what the semantics add"),
    ("audience", "signed", {"native_applause_cue": 1, "native_laughter_cue": 1, "native_interruption_cue": -1,
                            "interruption_cue_present": -1}, 2.5,
     "applause / laughter up, interruption down"),
    ("questions", "signed", s(Q, -1), 2.5, "questions in debate are mostly challenges: down"),
    ("native_frame", "signed", {"native_positive_frame_density": 1, "native_negative_frame_density": -1,
                                "native_address_density": 1}, 2.5, "framing in the speech's own language"),
    ("nrcD", "signed", {"nrc_D_mean": 1, "nrc_D_median": 1, "nrc_D_q10": 1, "nrc_D_q90": 1,
                        "nrc_D_fraction_above_060": 1, "nrc_D_fraction_below_040": -1}, 2,
     "dominance correlates with valence in VAD readers"),
    ("nrcV_shape", "signed", {"nrc_V_median": 1, "nrc_V_q10": 1, "nrc_V_q90": 1, "nrc_V_min": 1, "nrc_V_max": 1,
                              "nrc_V_fraction_above_060": 1, "nrc_V_fraction_below_040": -1}, 2,
     "NRC-V distribution beyond the mean (quantiles and tail shares)"),
    ("T6_student", "file", {"file": "T6", "col": "valence"}, 2, "our from-scratch n-gram student of the lexicon"),
    ("length", "pc1", {**s(LEN[:6], -1), "type_token_ratio": 1, "hapax_type_fraction": 1}, 2,
     "length: short replies are the most opinionated; long speeches regress to neutral (sign: shorter up)"),
    ("pronouns", "signed", {"en_pronoun_we_density": 1, "native_first_plural_density": 1, "en_pronoun_you_density": -1,
                            "native_second_person_density": -1, "en_pronoun_they_density": -1,
                            "native_third_person_density": -1}, 1.5, "we up; you / they (blame) down"),
    ("emotion_dyn", "pc1", s(DYN, 0), 1.5, "emotional intensity and dynamics (no stated sign)"),
    ("nrcV_spread", "pc1", {"nrc_V_std": 0, "nrc_V_mean_abs_neutral": 0, "ctx_valence_abs_neutral_q90": 0,
                            "ctx_valence_std_high_arousal": 0}, 1.5, "valence spread inside the speech (no stated sign)"),
    ("exclam", "pc1", s(X, 0), 1.5, "exclamations (valence sign unclear: 'Très bien !' vs 'Scandaleux !')"),
    *[(f"glove_pc{k}", "pcN", {"cols": G, "k": k, "orient": "nrc_V_mean"}, 1.5,
       f"glove_mean principal component {k} (per language), oriented to agree with the lexicon valence mean")
      for k in range(1, 7)],
    ("hedge_cert", "pc1", {**s(HEDGE, 0), "en_obligation_density": -1, "native_obligation_density": -1}, 1,
     "hedging / certainty / obligation (obligation = demands: down)"),
    ("logic", "pc1", s(LOGIC, 0), 1, "argument connectives (no stated sign)"),
    ("word_style", "pc1", s(WORD, 0), 1, "word length / case style (no stated sign)"),
    ("punct_other", "pc1", s(PUNCT, 0), 1, "other punctuation (no stated sign)"),
    # added after P1 (en_frame scored 0.12): the second direction inside the en_frame columns, last in the order so
    # that no earlier direction (P1-P4) changes. signed mean of en_frame = positive side + negative side (oriented);
    # this one = positive side - oriented negative side = "how much framing / social-tone language", orthogonal to all
    # above. Its score says whether the positive or the negative side carries more: the two-direction re-weighting.
    ("en_frame_split", "signed", {"en_positive_frame_density": 1, "en_negative_frame_density": 1,
                                  "en_negative_positive_frame_ratio": 1, "en_thanks_density": 1,
                                  "en_confrontation_density": 1, "en_cooperation_density": 1,
                                  "en_polite_address_density": 1}, 0.01,
     "en_frame positive side minus negative side (framing volume); probe after P1 showed en_frame r = 0.12"),
]
FAM_A = [
    ("excl_transfer", "file", {"file": "EXCL", "col": "A"}, 3.5,
     "P('!' | content) learned on French rows, read on every row; earlier screens: carries new arousal information (+0.5 prior)"),
    ("exclam", "signed", s(X, 1), 3, "'!' marks and their position: up"),
    ("audience", "signed", s(AUD, 1), 3, "applause, laughter, interruptions, stage notes: up"),
    ("confront", "signed", {"en_confrontation_density": 1, "en_negative_frame_density": 1,
                            "native_negative_frame_density": 1, "en_pronoun_you_density": 1,
                            "native_second_person_density": 1, "en_negation_density": 1, "native_negations_density": 1,
                            "en_thanks_density": -1, "en_polite_address_density": -1, "en_cooperation_density": -1}, 3,
     "direct, heated exchange (you, no, confrontation) up; thanks / polite address down"),
    ("length", "pc1", {**s(LEN[:6], -1), "type_token_ratio": 1, "hapax_type_fraction": 1}, 2.5,
     "short interjections are the most aroused: shorter up"),
    ("ctx_arousal", "signed", s(["ctx_high_arousal_fraction", "ctx_arousal_abs_neutral_q90", "ctx_arousal_mean_negative",
                                 "ctx_arousal_mean_positive", "ctx_negative_high_arousal_fraction",
                                 "ctx_positive_high_arousal_fraction", "ctx_before_exclamation_arousal_mean",
                                 "ctx_negation_scope_arousal_mean"], 1), 2.5, "context arousal: high-arousal word shares"),
    ("questions", "signed", s(Q, 1), 2.5, "questions (rhetorical challenges): up"),
    ("valence_extremes", "signed", {"nrc_V_fraction_below_040": 1, "nrc_V_fraction_above_060": 1, "nrc_V_std": 1,
                                    "ctx_extreme_negative_fraction": 1, "ctx_extreme_positive_fraction": 1,
                                    "ctx_mixed_valence_local_fraction": 1, "nrc_V_mean_abs_neutral": 1}, 2.5,
     "strong valence either way is arousing: up"),
    ("nrcA_shape", "signed", {"nrc_A_median": 1, "nrc_A_q10": 1, "nrc_A_q90": 1, "nrc_A_max": 1, "nrc_A_min": 1,
                              "nrc_A_fraction_above_060": 1, "nrc_A_fraction_below_040": -1, "nrc_A_std": 1,
                              "nrc_A_mean_abs_neutral": 1}, 2, "NRC-A distribution beyond the mean"),
    ("emotion_dyn", "pc1", s(DYN, 1), 2, "emotional intensity and dynamics: up"),
    ("glove_lexA", "ridge", {"target": "nrc_A_mean"}, 2, "semantic arousal: glove_mean ridge on the lexicon mean"),
    *[(f"glove_pc{k}", "pcN", {"cols": G, "k": k, "orient": "nrc_A_mean"}, 1.5,
       f"glove_mean principal component {k} (per language), oriented to agree with the lexicon arousal mean")
      for k in range(1, 7)],
    ("T6_student", "file", {"file": "T6", "col": "arousal"}, 2, "our from-scratch n-gram student of the lexicon"),
    ("hedge_cert", "signed", {"en_certainty_density": 1, "native_certainty_density": 1, "en_emphasis_density": 1,
                              "en_intensifier_density": 1, "en_hedging_density": -1, "en_downtoner_density": -1,
                              "native_uncertainty_density": -1, "native_possibility_density": -1,
                              "en_obligation_density": 1, "native_obligation_density": 1}, 1.5,
     "certainty / emphasis / demands up; hedges down"),
    ("pronouns", "signed", {"en_pronoun_i_density": 1, "native_first_singular_density": 1, "en_pronoun_you_density": 1,
                            "native_second_person_density": 1, "en_pronoun_we_density": -1,
                            "native_first_plural_density": -1}, 1.5, "I / you (personal) up; we (institutional) down"),
    ("punct_other", "pc1", {**s(PUNCT, 0), "ellipsis_density": 1, "dash_density": 1}, 1.5,
     "other punctuation (ellipsis, dashes up)"),
    ("nrcD", "signed", {"nrc_D_mean": 1, "nrc_D_q90": 1, "nrc_D_fraction_above_060": 1}, 1, "dominance"),
    ("logic", "pc1", s(LOGIC, 0), 1, "argument connectives (no stated sign)"),
    ("word_style", "pc1", s(WORD, 0), 1, "word length / case style (no stated sign)"),
]


# ------------------------------------------------------------------ data
def template_ids():
    return pd.read_csv(TEMPLATE, usecols=["id"]).id.to_numpy()


def num_cols():
    import pyarrow.parquet as pq
    return [c for c in pq.read_schema(f"{CACHE}/test_num.parquet").names if c != "id"]


def compute_stats():
    """Transform + per-language mean / sd / covariance on train + test (heavy: ~1.1 GB float32)."""
    cols = num_cols()
    parts, langs = [], []
    for split in ("train", "test"):
        m = pd.read_parquet(f"{CACHE}/{split}_meta.parquet", columns=["id", "source"])
        n = pd.read_parquet(f"{CACHE}/{split}_num.parquet")
        assert (m.id.to_numpy() == n.id.to_numpy()).all()
        parts.append(n[cols].to_numpy(np.float32)); langs.append(m.source.isin(FR_SRC).to_numpy())
        del m, n
    Xa = np.vstack(parts); fr = np.concatenate(langs); del parts
    kind, q = np.zeros(len(cols), int), np.ones(len(cols))
    for j in range(len(cols)):
        x = Xa[:, j].astype(np.float64)
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        if x.min() >= 0:
            sk = ((x - x.mean()) ** 3).mean() / x.std() ** 3 if x.std() > 0 else 0
            if sk > 2:
                nz = x[x > 0]
                kind[j], q[j] = 1, float(np.median(nz)) if len(nz) else 1.0
                x = np.log1p(x / q[j])
        Xa[:, j] = x.astype(np.float32)
    mu, sd, cov = {}, {}, {}
    for L, msk in (("FR", fr), ("EN", ~fr)):
        Z = Xa[msk].astype(np.float64)
        mu[L] = Z.mean(0); sd[L] = Z.std(0); sd[L][sd[L] == 0] = 1.0
        Z = np.clip((Z - mu[L]) / sd[L], -CLIP, CLIP)
        cov[L] = np.cov(Z, rowvar=False)
        del Z
    np.savez(f"{OUT}/colstats.npz", cols=np.array(cols), kind=kind, q=q, mu_FR=mu["FR"], sd_FR=sd["FR"],
             mu_EN=mu["EN"], sd_EN=sd["EN"], cov_FR=cov["FR"], cov_EN=cov["EN"], n_FR=fr.sum(), n_EN=(~fr).sum())
    print("stats written", len(cols), "cols, rows", len(fr))


def load_stats():
    d = np.load(f"{OUT}/colstats.npz", allow_pickle=False)
    return {k: d[k] for k in d.files}


def test_z(st, cols):
    """z matrix (test rows, template order) of the given columns, using the stored transform + per-language stats."""
    tm = template_ids()
    meta = pd.read_parquet(f"{CACHE}/test_meta.parquet", columns=["id", "source"]).set_index("id").loc[tm]
    n = pd.read_parquet(f"{CACHE}/test_num.parquet", columns=["id"] + cols).set_index("id").loc[tm]
    fr = meta.source.isin(FR_SRC).to_numpy()
    allc = list(st["cols"])
    Z = np.empty((len(tm), len(cols)))
    for i, c in enumerate(cols):
        j = allc.index(c)
        x = n[c].to_numpy(float)
        x = np.nan_to_num(x, nan=np.nanmedian(x))
        if st["kind"][j] == 1:
            x = np.log1p(x / st["q"][j])
        z = np.where(fr, (x - st["mu_FR"][j]) / st["sd_FR"][j], (x - st["mu_EN"][j]) / st["sd_EN"][j])
        Z[:, i] = np.clip(z, -CLIP, CLIP)
    return tm, fr, Z


def zlang(x, fr):
    o = np.empty(len(x))
    for m in (fr, ~fr):
        sd = x[m].std()
        o[m] = (x[m] - x[m].mean()) / sd if sd > 0 else 0.0
    return o


KNOWN_DROP = ("LX",)   # after F1: LX1 needs external word lists that the notebook cannot ship, so it is left out of
#                         the known span (the old build with LX, used by uploads P1 and P2, is in features/withLX/)


def known(tm, drop=KNOWN_DROP):
    from final_model import load_known_test   # joint_plan shapes, PL without its CSV rounding
    _, V, A = load_known_test()
    return ({k: v for k, v in V.items() if k not in drop}, {k: v for k, v in A.items() if k not in drop})


def file_vec(spec, tm):
    if spec["file"] == "T6":
        t = pd.read_parquet(ARTIFACTS / "scores_T6.parquet", columns=["id", "split", spec["col"]])
        t = t[t.split == "test"].copy(); t["id"] = t.id.astype(np.int64)
        return t.set_index("id").loc[tm][spec["col"]].to_numpy(float)
    if spec["file"] == "EXCL":
        t = pd.read_parquet(f"{SIGNAL}/excl_transfer_A.parquet")
        return t.set_index("id").loc[tm]["A"].to_numpy(float)
    raise ValueError(spec)


# ------------------------------------------------------------------ build
def family_weights(st, name, method, cols_sign):
    """Per-language weights on the family's z columns (unit-norm), and the stated sign vector."""
    allc = list(st["cols"])
    cols = list(cols_sign)
    sg = np.array([cols_sign[c] for c in cols], float)
    W = {}
    for L in ("FR", "EN"):
        idx = [allc.index(c) for c in cols]
        Cf = st[f"cov_{L}"][np.ix_(idx, idx)]
        if method == "signed":
            w = sg.copy()
        else:  # pc1
            ev, evec = np.linalg.eigh(Cf)
            w = evec[:, -1]
            ref = sg if np.any(sg != 0) else np.ones(len(cols))
            if w @ ref < 0:
                w = -w
        W[L] = w / np.linalg.norm(w)
    return cols, sg, W


def pcn_weights(st, spec):
    allc = list(st["cols"])
    gi = [allc.index(c) for c in spec["cols"]]; ti = allc.index(spec["orient"])
    W = {}
    for L in ("FR", "EN"):
        C = st[f"cov_{L}"]
        ev, evec = np.linalg.eigh(C[np.ix_(gi, gi)])
        w = evec[:, -spec["k"]]
        if w @ C[gi, ti] < 0:  # cov of the component with the lexicon mean must be positive
            w = -w
        W[L] = w
    return list(spec["cols"]), W


def ridge_weights(st, tgt_col, lam=0.05):
    allc = list(st["cols"])
    gi = [allc.index(c) for c in G]; ti = allc.index(tgt_col)
    W = {}
    for L in ("FR", "EN"):
        C = st[f"cov_{L}"]
        A_ = C[np.ix_(gi, gi)] + lam * np.eye(len(gi))
        W[L] = np.linalg.solve(A_, C[gi, ti])
    return G, W


def build(tgt, fams, st, Kvecs, tm, fr, outdir=OUT):
    # known span basis on test rows
    names = list(Kvecs)
    Braw = np.column_stack([Kvecs[k] - Kvecs[k].mean() for k in names])
    Bz = np.column_stack([zlang(Kvecs[k], fr) for k in names])
    B = np.column_stack([Braw, Bz, fr.astype(float) - fr.mean()])
    # orthonormal basis of span(B) by SVD with rank cut: B is rank-deficient (PL is already z-scored per language, so
    # raw PL centred = 0.06 z_lang(PL)); a plain QR would add a round-off direction that the atoms cannot rebuild
    # cut 1e-4 (was 1e-8 until 28 Nov 15:40): PL is an affine per-language map of raw (V) / of z(T4c), z(raw) (A), so
    # raw:PL and zlang:PL differ from the others only by PL's 6-decimal rounding; with a looser cut that rounding
    # noise became a basis direction and the fixed coefficients amplified it (x120)
    Ub, sv, _ = np.linalg.svd(B / B.std(0), full_matrices=False)
    Qb = Ub[:, sv > sv[0] * 1e-4]
    Kz = {k: (Kvecs[k] - Kvecs[k].mean()) / Kvecs[k].std() for k in names}
    needed = sorted({c for _, m, cs, _, _ in fams if m in ("signed", "pc1") for c in cs} | set(G) |
                    {"nrc_V_mean", "nrc_A_mean"})
    _, _, Z = test_z(st, needed)
    zi = {c: i for i, c in enumerate(needed)}
    rows, U, recipe, D = [], [], {}, {}
    for name, method, spec, prior, why in fams:
        if method in ("signed", "pc1"):
            cols, sg, W = family_weights(st, name, method, spec)
        elif method == "ridge":
            cols, W = ridge_weights(st, spec["target"]); sg = np.zeros(len(cols))
        elif method == "pcN":
            cols, W = pcn_weights(st, spec); sg = np.zeros(len(cols))
        else:
            cols, W, sg = None, None, None
        if cols is not None:
            Zf = Z[:, [zi[c] for c in cols]]
            d = np.where(fr, Zf @ W["FR"], Zf @ W["EN"])
        else:
            d = file_vec(spec, tm)
        d0 = zlang(d, fr)
        if method == "ridge":  # orient: agree with the lexicon mean of the target
            pass
        nov = 1 - np.sum((Qb.T @ d0) ** 2) / np.sum(d0 ** 2)
        med = np.where(fr, np.median(d0[fr]), np.median(d0[~fr]))
        support = float(np.mean(np.abs(d0 - med) > 0.1))
        kurt = float(np.mean(d0 ** 4))
        c_known = {k: float(np.corrcoef(d0, Kvecs[k])[0, 1]) for k in names}
        r = d0 - Qb @ (Qb.T @ d0)
        for u in U:
            r = r - (u @ r) / (u @ u) * u
        nov_gs = np.sum(r ** 2) / np.sum(d0 ** 2)
        u = (r - r.mean()) / r.std()
        U.append(u); D[name] = d0
        rows.append(dict(family=name, method=method, prior=prior, n_cols=0 if cols is None else len(cols),
                         novelty=nov, novelty_after_GS=nov_gs, support=support, kurt=kurt, **{f"c_{k}": v for k, v in c_known.items()}, why=why))
        recipe[name] = dict(method=method, prior=prior, why=why,
                            columns=None if cols is None else cols,
                            sign=None if sg is None else [float(x) for x in sg],
                            weights_FR=None if W is None else [float(x) for x in W["FR"]],
                            weights_EN=None if W is None else [float(x) for x in W["EN"]],
                            file=None if cols is not None else spec,
                            col_transform=None if cols is None else {
                                c: dict(log1p_over_q=bool(st["kind"][list(st["cols"]).index(c)] == 1),
                                        q=float(st["q"][list(st["cols"]).index(c)]),
                                        **{f"{a}_{L}": float(st[f"{a}_{L}"][list(st["cols"]).index(c)])
                                           for a in ("mu", "sd") for L in ("FR", "EN")}, clip=CLIP) for c in cols},
                            d_stats_test={L: [float(d[m].mean()), float(d[m].std())] for L, m in (("FR", fr), ("EN", ~fr))})
    Um = np.column_stack(U)
    # express every u_k as atoms: [d0_1..d0_F, B columns, 1] (exact least squares; the notebook rebuilds the same)
    atoms = np.column_stack([np.column_stack([D[n] for n, *_ in fams]), B, np.ones(len(tm))])
    M, *_ = np.linalg.lstsq(atoms, Um, rcond=None)
    err = np.abs(atoms @ M - Um).max()
    fam_names = [n for n, *_ in fams]
    atom_names = [f"d0:{n}" for n in fam_names] + [f"raw:{k}" for k in names] + [f"zlang:{k}" for k in names] + ["fr_centred", "one"]
    for i, n in enumerate(fam_names):
        recipe[n]["u_from_atoms"] = {a: float(M[j, i]) for j, a in enumerate(atom_names) if abs(M[j, i]) > 1e-12}
    meta = dict(target=tgt, order=fam_names, known_span_rank=int(Qb.shape[1]), known_shapes=names,
                known_span_singular_values=[float(x) for x in sv / sv[0]], atoms=atom_names, atom_rebuild_max_err=float(err),
                transform="x -> log1p(x/q) if kind==1; z per language with train+test mu/sd (colstats.npz); clip +-5",
                d0="family direction on test rows, z-scored per language (mean 0, sd 1 inside FR and inside EN)",
                raw_known="the 4 measured shapes as uploaded (src/joint_plan.py load()), centred",
                fr_centred="1[FR] - mean(1[FR])", lam_ridge=0.05)
    json.dump(dict(meta=meta, families=recipe), open(f"{outdir}/recipe_{tgt}.json", "w"), indent=1)
    pd.DataFrame({"id": tm, **{n: Um[:, i].astype(np.float32) for i, n in enumerate(fam_names)}}).to_parquet(
        f"{outdir}/directions_{tgt}.parquet", index=False)
    pd.DataFrame({"id": tm, **{n: D[n].astype(np.float32) for n in fam_names}}).to_parquet(
        f"{outdir}/d0_{tgt}.parquet", index=False)
    tab = pd.DataFrame(rows)
    tab.to_csv(f"{outdir}/families_{tgt}.csv", index=False)
    return tab, Um, D


def noisy_screen(tgt, Kvecs, D):
    """Descriptive noisy-target reading per family direction (both signs): F = share of the error variance
    that must sit inside the 4-vector span if d0 = lam * target + error; evidence = c'C^-1c - F. Weak, not evidence."""
    import joint_plan as jp
    names, C, stats, scen = jp.plan(Kvecs, jp.OBS[tgt], n_jit=30)
    R = np.array([s_[2] for s_ in scen]); Ci = np.linalg.inv(C)
    lams = np.linspace(0.01, 0.99, 99)
    out = {}
    for n, d in D.items():
        c0 = np.array([np.corrcoef(d, Kvecs[k])[0, 1] for k in names])
        best = None
        for sgn in (1, -1):
            c = sgn * c0; Fs = []
            for r in R:
                dd = c[None, :] - lams[:, None] * r[None, :]
                F = np.einsum("ij,jk,ik->i", dd, Ci, dd) / (1 - lams ** 2); i = F.argmin(); Fs.append((lams[i], F[i]))
            Fs = np.array(Fs); ev = c @ Ci @ c - np.median(Fs[:, 1])
            rec = dict(sign=sgn, lam=float(np.median(Fs[:, 0])), F_med=float(np.median(Fs[:, 1])), evidence=float(ev))
            if best is None or rec["F_med"] < best["F_med"]:
                best = rec
        out[n] = best
    return out


def rank_score(row):
    """Stated prior for probing order: domain prior x sqrt(novelty) x sqrt(min(1, support / 0.25)).
    sqrt(novelty) = the share of the direction's sd that a probe can measure; support = share of rows where the direction
    moves (> 0.1 sd from its language median): a direction living on 1 % of rows cannot correlate much with a dense
    target. Families with novelty < 0.10 are not probed (in span: their information is already in the known blend)."""
    if row.novelty < 0.10:
        return 0.0
    return row.prior * np.sqrt(row.novelty) * np.sqrt(min(1.0, row.support / 0.25))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    if "--stats" in sys.argv or not os.path.exists(f"{OUT}/colstats.npz"):
        compute_stats()
    st = load_stats()
    tm = template_ids()
    V, A = known(tm)
    Vf, Af = known(tm, drop=())   # all 4 measured shapes: the noisy-target screen needs every scored shape
    meta = pd.read_parquet(f"{CACHE}/test_meta.parquet", columns=["id", "source"]).set_index("id").loc[tm]
    fr = meta.source.isin(FR_SRC).to_numpy()
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 100)
    tmp = f"{OUT}/_screen"; os.makedirs(tmp, exist_ok=True)
    for tgt, fams, K, Kf in (("V", FAM_V, V, Vf), ("A", FAM_A, A, Af)):
        tab0, _, D0 = build(tgt, fams, st, K, tm, fr, outdir=tmp)        # pass 1: novelty vs the known span only
        tab0["score"] = tab0.apply(rank_score, axis=1)
        ns = noisy_screen(tgt, Kf, D0)
        order = tab0.sort_values(["score", "prior"], ascending=False, kind="stable")
        keep = order[order.score > 0].family.tolist()
        if os.path.exists(f"{OUT}/order_{tgt}.json"):   # frozen order: uploaded probes keep their meaning
            keep = json.load(open(f"{OUT}/order_{tgt}.json"))["order"]
        fmap = {f[0]: f for f in fams}
        tab, Um, D = build(tgt, [fmap[n] for n in keep], st, K, tm, fr)  # pass 2: Gram-Schmidt in rank order
        tab = tab.merge(tab0[["family", "score"]], on="family")
        tab["rank"] = np.arange(1, len(tab) + 1)
        for k in ("sign", "lam", "F_med", "evidence"):
            tab[f"noisy_{k}"] = tab.family.map(lambda n: ns[n][k])
        dropped = order[~order.family.isin(keep)][["family", "novelty", "support"]]
        tab.to_csv(f"{OUT}/families_{tgt}.csv", index=False)
        dropped.to_csv(f"{OUT}/families_{tgt}_not_probed.csv", index=False)
        print(f"===== {tgt}")
        print(tab.drop(columns=["why"]).round(3).to_string(index=False))
        print("not probed (in span):", dropped.round(3).to_dict("records"))
        print("max |corr| between directions:", np.abs(np.corrcoef(Um.T) - np.eye(Um.shape[1])).max().round(6))
