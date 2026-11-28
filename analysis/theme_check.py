"""Theme-tag precision check: draw (speech, theme) tag pairs for reading, build a human re-read sheet, score it.
Hi!ckathon #7, group38.

Usage:
  python analysis/theme_check.py [seed] [per_source]   # print a sample of STRICT tags (default seed 238, 8 each)
  python analysis/theme_check.py --sheet               # write the human re-read sheet (see below)
  python analysis/theme_check.py --score FILLED.csv    # precision from a filled sheet (csv or xlsx)

Status: the 32 strict and 30 loose pairs behind the precision figures in the paper were judged by an AI assistant,
not by a human.  That read is a spot-check only; it labels no data used by any model or trend.
The ``--sheet`` mode prepares the same check for a human reader:
  * part S = the SAME 32 strict pairs the AI assistant read (seed 238, 8 per parliament, all rows of train + test);
  * part L = 32 fresh LOOSE pairs (seed 338, 8 per parliament, same frame).  The first loose sample (30 pairs on the
    10k test sample) was drawn interactively and not saved, so it cannot be re-drawn exactly; a fresh sample measures
    the same quantity (loose-tag precision) on the full data.
  The sheet shows the full text (US "Mr./Ms. NAME." prefix removed), the theme and the matched dictionary terms, and
  three empty columns: ``verdict`` (yes / incidental / no), ``reader``, ``notes``.  No model score and no AI verdict
  are shown; the AI verdicts for part S sit in a separate key file used only by ``--score``.
Files (data, never in git), in $HK_OUT/frames/: theme_reread_sheet.csv (+ .xlsx twin) and
theme_reread_ai_key.csv; ``--score`` writes <filled sheet>_result.json next to the filled file.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import themes as T  # noqa: E402
from build_full import _US_PREFIX  # noqa: E402
from paths import CACHE, FRAMES as ART  # noqa: E402

SHEET = os.path.join(ART, "theme_reread_sheet.csv")
KEY = os.path.join(ART, "theme_reread_ai_key.csv")
# AI-assistant verdicts of the 32 strict pairs (seed 238): every pair "yes" except these
AI_STRICT = {4: "incidental", 8: "incidental", 11: "incidental", 19: "incidental", 21: "incidental", 32: "incidental",
             29: "no"}


def draw(prefix: str, seed: int, per: int) -> pd.DataFrame:
    """``per`` random (speech, theme) pairs per parliament among rows whose ``<prefix>01..10`` flag is set
    (prefix "st" = strict, "th" = loose).  Sources are drawn in sorted order from one generator, so a seed always
    gives the same pairs."""
    rng = np.random.default_rng(seed)
    cols = [f"{prefix}{i:02d}" for i in range(1, 11)]
    tg = pl.read_parquet(os.path.join(ART, "themes_all.parquet"), columns=["id", "split", "source", *cols]).to_pandas()
    picks = []
    for _, g in tg.groupby("source"):
        long = g.melt(id_vars=["id", "split", "source"], value_vars=cols)
        long = long[long.value]
        picks.append(long.iloc[rng.choice(len(long), per, replace=False)])
    return pd.concat(picks).reset_index(drop=True)


def with_text(pk: pd.DataFrame) -> pd.DataFrame:
    """Attach clean_text (US prefix removed) and year; ids repeat across splits, so join on (id, split)."""
    parts = []
    for sp in ("train", "test"):
        ids = pk.loc[pk.split == sp, "id"].tolist()
        if not ids:
            continue
        t = (pl.scan_parquet(os.path.join(CACHE, f"{sp}_text.parquet")).select(pl.col("id").cast(pl.Utf8), "clean_text")
             .filter(pl.col("id").is_in(ids)).collect())
        m = (pl.scan_parquet(os.path.join(CACHE, f"{sp}_meta.parquet")).select(pl.col("id").cast(pl.Utf8), "year")
             .filter(pl.col("id").is_in(ids)).collect())
        parts.append(t.join(m, on="id", how="left").with_columns(pl.lit(sp).alias("split")).to_pandas())
    pk = pk.merge(pd.concat(parts), on=["id", "split"], how="left", validate="many_to_one")
    texts, terms = [], []
    for r in pk.itertuples():
        t = r.clean_text
        if r.source == "us_congress" and (m := _US_PREFIX.match(t)):
            t = t[m.end():]
        th = r.variable[2:]
        hits = T.apply_polysemy_rule(T.find_matches(t, T.SOURCE_LANG[r.source]).get(th, []))
        texts.append(t)
        terms.append("; ".join(sorted({h[3] for h in hits})))
    return pk.assign(text=texts, matched_terms=terms, theme=pk.variable.str[2:],
                     theme_label=pk.variable.str[2:].map(T.THEME_SHORT))


def print_sample(seed: int, per: int) -> None:
    pk = with_text(draw("st", seed, per))
    for i, r in enumerate(pk.itertuples(), 1):
        print(f"### {i} | {r.source} | th{r.theme} {r.theme_label} | terms: {r.matched_terms.split('; ')}")
        print(r.text[:900])
        print()


def make_sheet() -> None:
    s = with_text(draw("st", 238, 8)).assign(sample="S strict (>= 2 distinct terms), seed 238")
    s["pair_id"] = [f"S{i:02d}" for i in range(1, len(s) + 1)]
    lo = with_text(draw("th", 338, 8)).assign(sample="L loose (>= 1 term), seed 338")
    lo["pair_id"] = [f"L{i:02d}" for i in range(1, len(lo) + 1)]
    sheet = pd.concat([s, lo], ignore_index=True)
    sheet["n_chars"] = sheet.text.str.len()
    sheet["verdict"], sheet["reader"], sheet["notes"] = "", "", ""
    cols = ["pair_id", "sample", "source", "year", "theme", "theme_label", "matched_terms", "n_chars", "text",
            "verdict", "reader", "notes"]
    sheet[cols].to_csv(SHEET, index=False, encoding="utf-8-sig")
    sheet[cols].to_excel(SHEET.replace(".csv", ".xlsx"), index=False)
    key = pd.DataFrame({"pair_id": s.pair_id, "ai_verdict": [AI_STRICT.get(i, "yes") for i in range(1, len(s) + 1)],
                        "id": s.id, "split": s.split})
    key.to_csv(KEY, index=False)
    print(f"sheet: {SHEET} ({len(sheet)} pairs; + .xlsx)\nAI key (strict part only, not for the reader): {KEY}")
    print(sheet.groupby(["sample", "source"]).size().to_string())


def wilson(k: float, n: float, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for k successes out of n."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (c - h, c + h)


def score(path: str) -> None:
    """Strict (yes) and lenient (yes + incidental) precision with Wilson CIs, per part and parliament."""
    f = pd.read_excel(path) if path.endswith(".xlsx") else pd.read_csv(path, encoding="utf-8-sig")
    f["verdict"] = f["verdict"].astype(str).str.strip().str.lower()
    ok = f.verdict.isin(["yes", "incidental", "no"])
    if (~ok).any():
        print(f"WARNING: {int((~ok).sum())} rows without a valid verdict (yes / incidental / no) are left out:",
              f.loc[~ok, "pair_id"].tolist())
    f = f[ok].assign(all="all")
    out = {"file": os.path.basename(path), "readers": sorted(f.reader.dropna().astype(str).unique().tolist()), "parts": []}
    for by in ("all", "source"):
        for (samp, src), g in f.groupby(["sample", by]):
            n, y, inc = len(g), int((g.verdict == "yes").sum()), int((g.verdict == "incidental").sum())
            out["parts"].append(dict(sample=samp, source=src, n=n, yes=y, incidental=inc, no=n - y - inc,
                                     strict_precision=y / n, strict_ci=wilson(y, n),
                                     lenient_precision=(y + inc) / n, lenient_ci=wilson(y + inc, n)))
    if os.path.exists(KEY):
        k = pd.read_csv(KEY).merge(f[["pair_id", "verdict"]], on="pair_id")
        if len(k):
            out["agreement_with_ai_strict_part"] = dict(
                n=len(k), exact=float((k.ai_verdict == k.verdict).mean()),
                yes_vs_not=float(((k.ai_verdict == "yes") == (k.verdict == "yes")).mean()))
    res = os.path.splitext(path)[0] + "_result.json"                    # next to the filled sheet
    with open(res, "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for p in out["parts"]:
        print(f"{p['sample'][:1]} {p['source']:12s} n={p['n']:2d}  strict {p['yes']}/{p['n']} = {p['strict_precision']:.0%} "
              f"[{p['strict_ci'][0]:.0%}, {p['strict_ci'][1]:.0%}]  lenient {p['lenient_precision']:.0%} "
              f"[{p['lenient_ci'][0]:.0%}, {p['lenient_ci'][1]:.0%}]")
    print("agreement with the AI-assistant read (strict part):", out.get("agreement_with_ai_strict_part"))
    print("saved:", res)


if __name__ == "__main__":
    if "--sheet" in sys.argv:
        make_sheet()
    elif "--score" in sys.argv:
        score(sys.argv[sys.argv.index("--score") + 1])
    else:
        print_sample(int(sys.argv[1]) if len(sys.argv) > 1 else 238, int(sys.argv[2]) if len(sys.argv) > 2 else 8)
