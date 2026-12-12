"""
src/data/normalizer.py
======================
Name normalisation utility — Section 7.2 of PROJECT_CONTEXT.md.

Rules applied in order:
1. Strip surrounding whitespace
2. Lowercase
3. Unicode NFKD decomposition + strip combining diacritics (ASCII-safe output)
4. Hyphens, apostrophes, periods → single space
5. Collapse multiple whitespace to one space
6. Drop known suffix tokens: jr, sr, ii, iii, iv (whole-token only)
7. Token-sort (tokens sorted alphabetically, re-joined)
8. Final strip

The token-sort step ensures that "Name Surname" and "Surname Name" normalise to
the same string, which is the dominant failure mode when matching stats sources
(which may list players by given-name first) against Transfermarkt (which uses
a single combined name field).

>>> normalize_name("Éric Cantona")
'cantona eric'
>>> normalize_name("O'Brien, Michael Jr.")
'brien michael o'
>>> normalize_name("Van Der Sar, Edwin")
'der edwin sar van'
>>> normalize_name("  Firmino  ")
'firmino'
"""

from __future__ import annotations

import re
import unicodedata

# Tokens that should be dropped from names (suffixes / generational markers)
_SUFFIX_TOKENS: frozenset[str] = frozenset({"jr", "sr", "ii", "iii", "iv"})

# Characters that should be treated as word separators
_SEPARATOR_RE = re.compile(r"[-''.]+")

# Collapse any run of whitespace to a single space
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_name(name: str) -> str:
    """Return the canonical normalised form of a player name.

    Parameters
    ----------
    name:
        Raw name string from any source.

    Returns
    -------
    str
        Lowercased, diacritic-stripped, separator-collapsed, suffix-dropped,
        token-sorted string.  Returns an empty string when *name* is blank.

    Raises
    ------
    TypeError
        When *name* is not a string.
    """
    if not isinstance(name, str):
        raise TypeError(f"normalize_name expects str, got {type(name).__name__!r}")

    # 1 & 2: strip + lowercase
    s = name.strip().lower()
    if not s:
        return ""

    # 3: Unicode NFKD → strip combining diacritics (category Mn)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if unicodedata.category(c) != "Mn")

    # 4: hyphens, apostrophes, periods → space
    s = _SEPARATOR_RE.sub(" ", s)

    # 5: collapse whitespace
    s = _WHITESPACE_RE.sub(" ", s).strip()

    # 6: split into tokens, drop suffix tokens
    tokens = [t for t in s.split() if t not in _SUFFIX_TOKENS]
    if not tokens:
        return ""

    # 7: token-sort
    tokens.sort()

    # 8: rejoin and final strip
    return " ".join(tokens).strip()
