"""Task 2, step 1: theme tags for every speech + one analysis frame.  Hi!ckathon #7, group38.

Needs the parquet cache (src/data_cache.py) and the score files (src/run_method.py T0 / T1, src/methods_t4a.py,
src/methods_t4c.py).  Run (~10 min with 3 workers, peak < 2 GB):

    python analysis/build_full.py            # tags + frames
    python analysis/build_full.py --frames   # frames only (tags already built)

Writes into $HK_OUT/frames/ (default outputs/frames/, never into git):
  themes_all.parquet     train + test, 1,242,708 rows
  themes_italy.parquet   Italy, 438,394 rows (Italian dictionary column)
      id (str), split, source, th01..th10 (bool, LOOSE = >= 1 term), dt01..dt10 (distinct dictionary terms),
      st01..st10 (bool, STRICT = >= 2 distinct terms of the theme), n_themes, n_themes_strict, theme_primary,
      theme_primary_strict ("00" = none), n_term_hits, text_hash (int64, blake2b of clean_text), n_chars,
      video_only (Assemblee "disponible uniquement en video" placeholders), procedural (vote / give-the-floor formula)
  frame_full.parquet     train + test: meta + controls + cues + every score version
  frame_italy.parquet    same for Italy

Score versions are a parameter (``SCORES``): a new score file needs one line there; every later script reads
the column names ``<version>_V`` / ``<version>_A`` (+ T1 variants) from the frame.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import themes as T  # noqa: E402
from paths import CACHE, FRAMES as ART, SCORES as SCORE_DIR  # noqa: E402

THEMES = [f"{i:02d}" for i in range(1, 11)]
N_WORKERS = int(os.environ.get("HK38_WORKERS", "3"))   # 3 workers keep the peak under 2 GB on a 16 GB laptop

# score versions: name -> (file, {frame column suffix: file column}).  Keep this the ONLY place that names them.
SCORES = {
    "T0": ("scores_T0.parquet", {"V": "valence", "A": "arousal"}),
    "T1": ("scores_T1.parquet", {"V": "valence", "A": "arousal", "A_nocue": "a_nocue", "V_noshrink": "v_noshrink",
                                 "A_noshrink": "a_noshrink", "V_neutral": "v_neutralprior",
                                 "A_neutral": "a_neutralprior", "relV": "rel_v", "relA": "rel_a"}),
}
NUM_COLS = ["log_n_words", "log_n_characters", "nrc_hit_count_log", "nrc_word_coverage", "nrc_V_mean", "nrc_A_mean",
            "exclamation_present", "question_present", "interruption_cue_present", "native_applause_cue",
            "native_laughter_cue", "native_interruption_cue", "native_exclamation_sentence_fraction",
            "native_end_exclamation", "native_bracketed_stage_density", "ctx_emotional_word_density_first_third",
            "ctx_emotional_word_density_last_third", "ctx_high_arousal_fraction"]

# US rows start with "Mr./Ms. NAME." (99.6 % of them); the name leaks into lexicon features, so it is stripped before
# any text measure we build (theme tags, vocabulary) and kept as ``speaker``.
_US_PREFIX = re.compile(r"^((?:Mr|Mrs|Ms|Miss|Dr)\.\s+[A-Za-z'\-]+(?:\s+[A-Z][A-Za-z'\-]+)*"
                        r"(?:\s+of\s+[A-Z][a-z]+(?:\s[A-Z][a-z]+)?)?\.)\s+")
_VIDEO = re.compile(r"disponible uniquement en video|uniquement disponible en video", re.I)
_PROC = re.compile(r"je mets aux voix|quel est l'avis|la parole est a |scrutin|^\W*(favorable|defavorable|il est defendu|"
                   r"je demande la parole)\W*$|will the hon\. (gentleman|lady|member) give way|"
                   r"i ask unanimous consent|i suggest the absence of a quorum|"
                   # Italian vote / floor formulas (added after reading Italy rows tagged "institutions")
                   r"passiamo ai voti|indico la votazione|pongo in votazione|ha facolta di parlare|"
                   r"la seduta e (aperta|tolta|sospesa)|dichiaro aperta la votazione", re.I)


def _hash(text: str) -> int:
    """Stable 64-bit hash of a text (blake2b), so duplicates can be found without keeping the text."""
    return int.from_bytes(hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest(), "little", signed=True)


def tag_batch(job: tuple[str, int]) -> pd.DataFrame:
    """Worker: tag one parquet row group of one split.  Reads text + meta of that row group only."""
    split, rg = job
    txt = pq.ParquetFile(os.path.join(CACHE, f"{split}_text.parquet")).read_row_group(rg).to_pandas()
    meta = pq.ParquetFile(os.path.join(CACHE, f"{split}_meta.parquet")).read_row_group(rg, columns=["id", "source"]).to_pandas()
    if len(txt) != len(meta) or not (txt["id"].astype(str).to_numpy() == meta["id"].astype(str).to_numpy()).all():
        meta = (pl.scan_parquet(os.path.join(CACHE, f"{split}_meta.parquet")).select("id", "source")
                .filter(pl.col("id").is_in(txt["id"].tolist())).collect().to_pandas()
                .set_index("id").reindex(txt["id"]).reset_index())
    lang = meta["source"].map(T.SOURCE_LANG).to_numpy()
    texts = txt["clean_text"].astype(str).to_numpy()
    n = len(texts)
    dt = np.zeros((n, 10), dtype=np.uint8)
    nh = np.zeros(n, dtype=np.uint16)
    hashes = np.zeros(n, dtype=np.int64)
    nchar = np.zeros(n, dtype=np.int32)
    video = np.zeros(n, dtype=bool)
    proc = np.zeros(n, dtype=bool)
    speaker = np.full(n, None, dtype=object)
    for i, (t, lg) in enumerate(zip(texts, lang)):
        if meta["source"].iat[i] == "us_congress":
            m = _US_PREFIX.match(t)
            if m:
                speaker[i] = m.group(1)
                t = t[m.end():]
        terms = T.tag_terms(t, lg)
        for th, s in terms.items():
            dt[i, int(th) - 1] = min(len(s), 255)
        nh[i] = min(sum(len(s) for s in terms.values()), 65535)
        hashes[i] = _hash(t)
        nchar[i] = len(t)
        f = T.fold(t)
        video[i] = bool(_VIDEO.search(f))
        proc[i] = bool(_PROC.search(f))
    out = pd.DataFrame(dt, columns=[f"dt{t}" for t in THEMES])
    out.insert(0, "id", txt["id"].astype(str).to_numpy())
    out.insert(1, "split", split)
    out.insert(2, "source", meta["source"].to_numpy())
    out["n_term_hits"] = nh
    out["text_hash"] = hashes
    out["n_chars"] = nchar
    out["video_only"] = video
    out["procedural"] = proc
    out["speaker"] = speaker
    return out


def finish_tags(df: pd.DataFrame) -> pd.DataFrame:
    """Derive loose / strict flags, counts and primary themes from the distinct-term counts."""
    dt = df[[f"dt{t}" for t in THEMES]].to_numpy()
    for k, t in enumerate(THEMES):
        df[f"th{t}"] = dt[:, k] >= 1
        df[f"st{t}"] = dt[:, k] >= 2
    df["n_themes"] = (dt >= 1).sum(axis=1).astype(np.int8)
    df["n_themes_strict"] = (dt >= 2).sum(axis=1).astype(np.int8)
    df["theme_primary"] = T.primary_theme(dt)
    dts = np.where(dt >= 2, dt, 0)
    df["theme_primary_strict"] = T.primary_theme(dts)
    return df


def build_tags(only: str | None = None) -> None:
    """Tag train + test (-> themes_all.parquet) and Italy (-> themes_italy.parquet) with a process pool."""
    os.makedirs(ART, exist_ok=True)
    for name, splits in (("themes_all", ["train", "test"]), ("themes_italy", ["italy"])):
        if only and name != only:
            continue
        jobs = [(sp, rg) for sp in splits
                for rg in range(pq.ParquetFile(os.path.join(CACHE, f"{sp}_text.parquet")).num_row_groups)]
        t0 = time.time()
        with ProcessPoolExecutor(max_workers=N_WORKERS) as ex:
            parts = list(ex.map(tag_batch, jobs))
        df = finish_tags(pd.concat(parts, ignore_index=True))
        df.to_parquet(os.path.join(ART, f"{name}.parquet"), index=False)
        print(f"{name}: {len(df):,} rows in {time.time() - t0:.0f}s; tagged share by source:",
              df.groupby("source")["n_themes"].apply(lambda x: round((x > 0).mean() * 100, 1)).to_dict(),
              "strict:", df.groupby("source")["n_themes_strict"].apply(lambda x: round((x > 0).mean() * 100, 1)).to_dict(),
              flush=True)
        del parts, df


def build_frame(splits: list[str], themes_file: str, out_name: str) -> None:
    """Join meta + numeric controls/cues + every score version + theme tags into one compact frame (float32)."""
    frames = []
    for sp in splits:
        m = (pl.scan_parquet(os.path.join(CACHE, f"{sp}_meta.parquet"))
             .select(pl.col("id").cast(pl.Utf8), "source", "date", "year"))
        n = (pl.scan_parquet(os.path.join(CACHE, f"{sp}_num.parquet"))
             .select(pl.col("id").cast(pl.Utf8), *NUM_COLS))
        f = m.join(n, on="id", how="left").with_columns(pl.lit(sp).alias("split")).collect()
        # transcript order (ids follow the sitting order within a split): sort by the numeric id, then flag
        # whether the NEXT row of the same sitting (same source and date) is a short "!" interjection (<= 6 words)
        f = (f.with_columns(pl.col("id").str.replace("it_", "").cast(pl.Int64).alias("_ord")).sort("_ord")
             .with_columns((pl.col("log_n_words").exp() - 1).round(0).alias("_w")))
        same = (pl.col("source").shift(-1) == pl.col("source")) & (pl.col("date").shift(-1) == pl.col("date"))
        f = f.with_columns(
            (same & (pl.col("_w").shift(-1) <= 6) & (pl.col("exclamation_present").shift(-1) == 1))
            .fill_null(False).alias("next_short_excl"),
            (same & (pl.col("_w").shift(-1) <= 6)).fill_null(False).alias("next_short"),
            same.fill_null(False).alias("has_next"),
        ).drop("_ord", "_w")
        frames.append(f)
    d = pl.concat(frames)
    del frames
    for ver, (fname, cols) in SCORES.items():
        path = os.path.join(SCORE_DIR, fname)
        if not os.path.exists(path):
            print("missing score file, skipped:", path)
            continue
        s = (pl.scan_parquet(path).filter(pl.col("split").is_in(splits))
             .select("id", *[pl.col(c).cast(pl.Float32).alias(f"{ver}_{k}") for k, c in cols.items()]).collect())
        d = d.join(s, on="id", how="left")
    th = pl.read_parquet(os.path.join(ART, themes_file)).drop("split", "source")
    d = d.join(th, on="id", how="left")
    d = d.with_columns(
        pl.col("date").dt.month().cast(pl.Int8).alias("month"),
        (pl.col("log_n_words").exp() - 1).round(0).cast(pl.Int32).alias("n_words"),
        (pl.col("nrc_hit_count_log").exp() - 1).round(0).cast(pl.Int32).alias("n_hits"),
        pl.len().over(["source", "text_hash"]).cast(pl.Int32).alias("text_repeats"),
        (pl.int_range(pl.len()).over(["source", "text_hash"]) == 0).alias("first_of_text"),
    )
    # row types: procedural formula / interjection (< 10 words) / short (10-19) / substantive (>= 20)
    d = d.with_columns(
        pl.when(pl.col("procedural")).then(pl.lit("procedural"))
        .when(pl.col("n_words") < 10).then(pl.lit("interjection"))
        .when(pl.col("n_words") < 20).then(pl.lit("short"))
        .otherwise(pl.lit("substantive")).alias("row_type"),
        # transcript-format eras: Assemblee stage directions vanish mid-2013, numbering changes 2021;
        # Italy: PRESIDENTE labels from 2013, accents restored from 2018.  Other sources: one era.
        pl.when((pl.col("source") == "assemblee") & (pl.col("date") >= pl.date(2021, 1, 1))).then(pl.lit(3))
        .when((pl.col("source") == "assemblee") & (pl.col("date") >= pl.date(2013, 6, 1))).then(pl.lit(2))
        .when((pl.col("source") == "italy") & (pl.col("year") >= 2018)).then(pl.lit(3))
        .when((pl.col("source") == "italy") & (pl.col("year") >= 2013)).then(pl.lit(2))
        .otherwise(pl.lit(1)).cast(pl.Int8).alias("format_era"),
    )
    d = d.with_columns([pl.col(c).cast(pl.Float32) for c, t in d.schema.items() if t == pl.Float64])
    d.write_parquet(os.path.join(ART, f"{out_name}.parquet"))
    print(out_name, d.shape, "null scores:", {c: d[c].null_count() for c in d.columns if c[:3] in ("T0_", "T1_")},
          "null themes:", d["dt01"].null_count(), flush=True)


if __name__ == "__main__":
    if "--italy" in sys.argv:                      # Italy only (tags + frame)
        build_tags(only="themes_italy")
        build_frame(["italy"], "themes_italy.parquet", "frame_italy")
        sys.exit(0)
    if "--frames" not in sys.argv:
        build_tags()
    build_frame(["train", "test"], "themes_all.parquet", "frame_full")
    build_frame(["italy"], "themes_italy.parquet", "frame_italy")
