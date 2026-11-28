"""Theme tagging of parliamentary speeches with the organisers' 10-theme dictionary.

Hi!ckathon #7, group38.  Dictionary: ``dictionnaire_thematiques_parlement.xlsx`` in the organisers' data folder
(10 sheets, ~50 terms each; columns N, Terme (FR), English, Italiano, Type, Polysemique).

Rules implemented (see ``tag_speeches``):
  * language by parliament: assemblee/senat -> FR terms, uk_commons/us_congress -> EN terms, Italy -> IT terms;
  * matching is case-insensitive, accent-insensitive, and only on word boundaries (no match inside a longer word);
    short upper-case acronyms from the dictionary (PME, UN, AI, CAP, ...) are matched case-SENSITIVELY, otherwise
    "un" (French article) or "cap" would fire everywhere (a documented refinement of "case-insensitive");
  * a regular plural ("s"/"es"/"x") of the last word is accepted ("pension" matches "pensions");
  * ``clean_institutional=True`` (default, "v2"): the parliament's own name is not a topic.  Dictionary terms that
    just name the chamber (Senat, Assemblee nationale, Senate, National Assembly, Appropriations) are dropped and,
    for English, committee names ("Committee on Appropriations", "Committee on Health, Education, Labor and
    Pensions") are blanked before matching.  Added after reading 30 tags of the raw dictionary ("v1"), where these
    were the main false positives; ``clean_institutional=False`` gives the untouched dictionary;
  * multi-label: a speech can carry several themes;
  * polysemous terms (flag "oui") count only if the same speech contains a second, different term of the same theme
    (the second term must not overlap the polysemous match).

No data is stored in git; run this module as a script to tag the 10k sample and print coverage.

    python analysis/themes.py            # coverage on sample_x_test.csv
"""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache

import pandas as pd

from paths import DATA

DICT_PATH = os.path.join(DATA, "dictionnaire_thematiques_parlement.xlsx")
SAMPLE_PATH = os.path.join(DATA, "sample_x_test.csv")

SOURCE_LANG = {"assemblee": "fr", "senat": "fr", "uk_commons": "en", "us_congress": "en", "italy": "it"}
LANG_COLUMN = {"fr": "Terme (FR)", "en": "English", "it": "Italiano"}
# plural endings accepted on the last word of a term
PLURAL_SUFFIX = {"fr": "(?:s|x)?", "en": "(?:s|es)?", "it": ""}

THEME_SHORT = {
    "01": "Economy & jobs", "02": "Public finances", "03": "Pensions & social", "04": "Immigration & asylum",
    "05": "Europe & sovereignty", "06": "Climate & energy", "07": "Health & pandemic",
    "08": "Institutions & democracy", "09": "International & defence", "10": "Digital, AI & information",
}

# dictionary terms (folded, lower-case) that only name the chamber itself -> not a topic (v2 cleaning)
SELF_REFERENCE = {
    "fr": {"senat", "assemblee nationale"},
    "en": {"senate", "national assembly", "appropriations"},
    "it": {"senato", "camera dei deputati"},
}
# "Committee on Appropriations", "Subcommittee on Health, Education, Labor, and Pensions" -> blanked (English only)
_COMMITTEE = re.compile(
    r"\b(?:Sub)?[Cc]ommittees?\s+on\s+(?:the\s+)?[A-Z][\w&'-]*(?:(?:,\s*(?:and\s+)?|\s+and\s+|\s+of\s+|\s+the\s+|\s+)[A-Z][\w&'-]*)*")

_COMBINING = re.compile(r"[̀-ͯ]")


def fold(text: str) -> str:
    """Remove accents and unify apostrophes/ligatures; keeps the original letter case.

    >>> fold("L’État de droit, œuvre d'été")
    "L'Etat de droit, oeuvre d'ete"
    """
    t = unicodedata.normalize("NFKD", str(text))
    t = _COMBINING.sub("", t)
    for a, b in (("’", "'"), ("‘", "'"), ("`", "'"), ("´", "'"), ("œ", "oe"),
                 ("Œ", "OE"), ("æ", "ae"), ("Æ", "AE")):
        t = t.replace(a, b)
    return t


@dataclass(frozen=True)
class Term:
    """One dictionary entry in one language."""
    theme: str          # "01" .. "10"
    idx: int            # N-degree in the sheet
    text: str           # the surface form (original accents)
    polysemous: bool


@lru_cache(maxsize=1)
def load_dictionary(path: str = DICT_PATH) -> dict[str, dict[str, list[Term]]]:
    """Read the Excel dictionary -> ``{lang: {theme_id: [Term, ...]}}`` for fr / en / it.

    The sheets have a blank first row, then the header row (N, Terme (FR), English, Italiano, Type, Polysemique).
    Duplicate terms inside a theme/language are dropped.
    """
    xl = pd.ExcelFile(path)
    out: dict[str, dict[str, list[Term]]] = {l: {} for l in LANG_COLUMN}
    for sheet in xl.sheet_names:
        theme = sheet[:2]
        df = pd.read_excel(xl, sheet, header=2)
        df.columns = ["n", "fr", "en", "it", "type", "poly"]
        df = df.dropna(subset=["fr"])
        for lang in LANG_COLUMN:
            seen: set[str] = set()
            terms: list[Term] = []
            for _, r in df.iterrows():
                txt = str(r[lang]).strip()
                key = fold(txt).lower()
                if not txt or txt == "nan" or key in seen:
                    continue
                seen.add(key)
                terms.append(Term(theme, int(r["n"]), txt, str(r["poly"]).strip().lower() == "oui"))
            out[lang][theme] = terms
    return out


def _is_acronym(term: str) -> bool:
    """True for short all-capital tokens (<=5 chars, e.g. PME, UN, AI, 5G, 49.3, COP21): matched case-sensitively."""
    t = fold(term)
    return len(t) <= 5 and any(c.isalpha() for c in t) and t == t.upper() and " " not in t


def term_regex(term: str, lang: str, inflect: bool = True) -> str:
    """Regex source (no flags) for one dictionary term.

    Spaces become ``\\s+``, hyphens ``[-\\s]``; acronyms are wrapped in ``(?-i:...)`` (case-sensitive island).
    The boundary lookarounds are added by the caller (around the whole alternation).
    """
    t = fold(term).strip()
    if _is_acronym(term):
        return "(?-i:" + re.escape(t) + ")"
    parts = re.split(r"(\s+|-)", t)
    rx = "".join(r"\s+" if p.isspace() else (r"[-\s]" if p == "-" else re.escape(p)) for p in parts if p != "")
    if inflect and t[-1:].isalpha():
        rx += PLURAL_SUFFIX[lang]
    return rx


@lru_cache(maxsize=None)
def _compiled(lang: str, inflect: bool = True):
    """Per theme: (compiled alternation, list of Terms in alternation order). Longest term first so that phrases win
    over the words they contain (the sub-word is then consumed and cannot count as a 'second term')."""
    d = load_dictionary()[lang]
    out = {}
    for theme, terms in d.items():
        order = sorted(range(len(terms)), key=lambda i: -len(fold(terms[i].text)))
        groups = [f"(?P<t{k}>{term_regex(terms[i].text, lang, inflect)})" for k, i in enumerate(order)]
        pat = r"(?<![A-Za-z0-9])(?:" + "|".join(groups) + r")(?![A-Za-z0-9])"
        out[theme] = (re.compile(pat, re.IGNORECASE), [terms[i] for i in order])
    return out


def find_matches(text: str, lang: str, inflect: bool = True,
                 clean_institutional: bool = True) -> dict[str, list[tuple[Term, int, int, str]]]:
    """All dictionary matches of one speech, per theme, *before* the polysemy rule.

    Returns ``{theme: [(Term, start, end, matched_text), ...]}`` (non-overlapping, leftmost-longest).
    With ``clean_institutional`` the chamber-naming terms are dropped and English committee names are blanked.
    """
    t = fold(text)
    drop = SELF_REFERENCE[lang] if clean_institutional else set()
    if clean_institutional and lang == "en":
        t = _COMMITTEE.sub(lambda m: " " * len(m.group(0)), t)
    res: dict[str, list] = {}
    for theme, (rx, terms) in _compiled(lang, inflect).items():
        hits = []
        for m in rx.finditer(t):
            k = int(m.lastgroup[1:])
            if fold(terms[k].text).lower() in drop:
                continue
            hits.append((terms[k], m.start(), m.end(), m.group(0)))
        if hits:
            res[theme] = hits
    return res


def apply_polysemy_rule(hits: list[tuple[Term, int, int, str]]) -> list[tuple[Term, int, int, str]]:
    """Keep non-polysemous hits; keep a polysemous hit only if a *different* term of the same theme also occurs.

    Matches never overlap (single alternation), so any other hit is automatically a separate span.
    """
    kept = []
    for h in hits:
        if not h[0].polysemous:
            kept.append(h)
        elif any(o[0].idx != h[0].idx for o in hits):
            kept.append(h)
    return kept


def tag_text(text: str, lang: str, inflect: bool = True, clean_institutional: bool = True) -> dict[str, list[str]]:
    """Themes of ONE speech -> ``{theme: [matched strings]}`` after the polysemy rule (empty dict = untagged)."""
    out = {}
    for theme, hits in find_matches(text, lang, inflect, clean_institutional).items():
        kept = apply_polysemy_rule(hits)
        if kept:
            out[theme] = [h[3] for h in kept]
    return out


def tag_speeches(df: pd.DataFrame, text_col: str = "clean_text", source_col: str = "source",
                 default_lang: str | None = None, inflect: bool = True,
                 clean_institutional: bool = True) -> pd.DataFrame:
    """Tag every speech of ``df`` with the 10 themes (multi-label).

    Parameters
    ----------
    df : frame with the text and (optionally) the parliament column.
    clean_institutional : see module docstring (v2 cleaning of chamber names / committee names).
    default_lang : language for rows whose source is missing/unknown ("it" for the Italy file, which has no source).
    Returns a frame indexed like ``df`` with boolean columns ``th01..th10``, integer ``n_themes`` and
    ``n_hits`` (total matched terms kept), ``dt01..dt10`` (distinct matched strings per theme: use ``dt >= 2`` for a
    stricter, higher-precision tag) and ``lang``.  Nothing from ``df`` is copied except the index.
    """
    if source_col in df.columns:
        lang = df[source_col].map(SOURCE_LANG)
    else:
        lang = pd.Series(index=df.index, dtype=object)
    if default_lang:
        lang = lang.fillna(default_lang)
    if lang.isna().any():
        raise ValueError("unknown source and no default_lang given")
    themes = [f"{i:02d}" for i in range(1, 11)]
    flags = {f"th{t}": [] for t in themes}
    dist = {f"dt{t}": [] for t in themes}   # distinct dictionary TERMS per theme (strictness knob: dt >= 2)
    nh = []
    for text, lg in zip(df[text_col].astype(str).to_numpy(), lang.to_numpy()):
        terms = tag_terms(text, lg, inflect, clean_institutional)
        for t in themes:
            flags[f"th{t}"].append(t in terms)
            dist[f"dt{t}"].append(len(terms.get(t, ())))
        nh.append(sum(len(v) for v in terms.values()))
    out = pd.DataFrame({**flags, **dist}, index=df.index)
    out["n_themes"] = out[[f"th{t}" for t in themes]].sum(axis=1).astype(int)
    out["n_hits"] = nh
    out["lang"] = lang.to_numpy()
    return out


def tag_terms(text: str, lang: str, inflect: bool = True, clean_institutional: bool = True) -> dict[str, set[int]]:
    """Themes of ONE speech -> ``{theme: {dictionary term numbers kept}}`` after the polysemy rule.

    "pension" and "pensions" are the same dictionary term, so ``len(result[theme])`` counts *distinct terms*
    (a count of distinct matched strings would count inflections twice).
    """
    out = {}
    for theme, hits in find_matches(text, lang, inflect, clean_institutional).items():
        kept = apply_polysemy_rule(hits)
        if kept:
            out[theme] = {h[0].idx for h in kept}
    return out


def primary_theme(dt) -> "np.ndarray":
    """Primary theme per row from an (n, 10) array of distinct-term counts: the theme with most distinct terms
    (ties -> lowest theme number); "00" if no theme."""
    import numpy as np
    dt = np.asarray(dt)
    prim = dt.argmax(axis=1)
    return np.where(dt.max(axis=1) > 0, np.char.zfill((prim + 1).astype(str), 2), "00")


def coverage_table(df: pd.DataFrame, tags: pd.DataFrame, by: str = "source") -> pd.DataFrame:
    """Share (%) of speeches carrying each theme, per parliament, plus untagged share and n.

    Shares are on ALL speeches of the group (a speech with 2 themes counts in both columns).
    """
    cols = [c for c in tags.columns if c.startswith("th")]
    t = tags[cols].astype(float).groupby(df[by]).mean() * 100
    t["untagged_%"] = (tags["n_themes"] == 0).groupby(df[by]).mean() * 100
    t["multi_theme_%"] = (tags["n_themes"] >= 2).groupby(df[by]).mean() * 100
    t["n"] = df.groupby(by).size()
    return t.round(1)


if __name__ == "__main__":
    data = pd.read_csv(SAMPLE_PATH, usecols=["id", "clean_text", "date", "source"])
    tg = tag_speeches(data)
    print("v2 (institutional names cleaned)")
    print(coverage_table(data, tg).to_string())
    print("overall untagged %:", round((tg.n_themes == 0).mean() * 100, 1))
    tg1 = tag_speeches(data, clean_institutional=False)
    print("v1 (raw dictionary)")
    print(coverage_table(data, tg1).to_string())
    print("overall untagged %:", round((tg1.n_themes == 0).mean() * 100, 1))
