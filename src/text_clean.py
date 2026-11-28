"""Text tokenisation and cleaning used by the lexicon methods (T4a, T4c).

* ``WORD_RE``: runs of Unicode letters, casefolded. On 20,000 rows per source it reproduces the organisers'
  ``log_n_words`` count exactly (100 % of rows), so it is their word tokenizer.
* ``clean_for_scoring`` removes text that is not the speaker's own words before we score a speech:
  the US "Mr./Ms. NAME." speaker prefix and "(... revise and extend his remarks.)" notes; French stage directions
  (every parenthesis in assemblée rows up to 2013, keyword-matched parentheses later and in the sénat).
  The organisers' NRC sums were computed on the *uncleaned* text, so lexicon recovery uses ``tokenize`` on the raw
  text and only scoring uses the cleaned text.
* ``is_placeholder`` flags the video-only rows ("Intervention uniquement disponible en vidéo...").
* ``split_sentences`` splits after . ! ? and the ellipsis character (and newlines).
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

WORD_RE = re.compile(r"[^\W\d_]+")
US_PREFIX = re.compile(r"^\s*(?:(?:Mr|Ms|Mrs|Miss|Dr)\.\s+[^.]{1,60}?|The\s+(?:[A-Z]{2,}\s*)+(?:pro\s+tempore)?"
                       r"(?:\s*\([^)]*\))?)\.\s*")
US_NOTE = re.compile(r"\((?:Mr|Ms|Mrs|Miss)\.[^)]*revise and extend[^)]*\)", re.IGNORECASE)
ALL_PARENS = re.compile(r"\([^)]*\)")
FR_STAGE = re.compile(r"\([^)]*?(?:applaudissements|exclamations|rires|protestations|murmures|mouvements|sourires|"
                      r"vives|brouhaha|huées|bruit|interruptions?)[^)]*\)", re.IGNORECASE)
PLACEHOLDER = re.compile(r"uniquement disponible en vidéo|disponible uniquement en vidéo", re.IGNORECASE)
SENT_SPLIT = re.compile(r"(?<=[.!?\u2026])\s+|\n+")  # \u2026 = the ellipsis character

LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italy": "it"}
NEGATORS = {
    "en": {"not", "no", "never", "nor", "neither", "nobody", "nothing", "none", "nowhere", "cannot", "without", "t"},
    "fr": {"ne", "n", "pas", "non", "jamais", "rien", "aucun", "aucune", "ni", "sans", "nullement", "guère"},
    "it": {"non", "mai", "niente", "nulla", "nessuno", "nessuna", "né", "senza", "neanche", "nemmeno", "neppure"},
}
NEG_SCOPE = 3  # VADER looks three tokens back from a sentiment word


def tokenize(text: str) -> list[str]:
    """Casefolded letter runs (the organisers' word tokenizer)."""
    return WORD_RE.findall(text.casefold())


def is_placeholder(text: pd.Series) -> np.ndarray:
    """True for the video-only placeholder rows (no speech content)."""
    return text.str.contains(PLACEHOLDER).to_numpy()


def clean_for_scoring(text: pd.Series, source: pd.Series, year: pd.Series) -> pd.Series:
    """Remove speaker prefixes, procedural notes and stage directions (see module docstring)."""
    out = text.copy()
    us = (source == "us_congress").to_numpy()
    if us.any():
        out[us] = out[us].str.replace(US_PREFIX, "", n=1, regex=True).str.replace(US_NOTE, " ", regex=True)
    fr = source.isin(["assemblee", "senat"]).to_numpy()
    old = ((source == "assemblee") & (year.fillna(9999) <= 2013)).to_numpy()
    if old.any():
        out[old] = out[old].str.replace(ALL_PARENS, " ", regex=True)
    if fr.any():
        out[fr] = out[fr].str.replace(FR_STAGE, " ", regex=True)
    return out


def split_sentences(text: str) -> list[str]:
    """Sentence-like segments that contain at least one letter."""
    return [s for s in SENT_SPLIT.split(text) if WORD_RE.search(s)]


def mark_negation(tokens: list[str], lang: str) -> list[str]:
    """Prefix ``NEG_`` to the tokens that follow a negator within ``NEG_SCOPE`` tokens (negators themselves stay)."""
    neg = NEGATORS[lang]
    out, left = [], 0
    for tok in tokens:
        if tok in neg:
            out.append(tok)
            left = NEG_SCOPE
        elif left > 0:
            out.append("NEG_" + tok)
            left -= 1
        else:
            out.append(tok)
    return out
