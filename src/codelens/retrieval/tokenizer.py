"""Code-aware tokenizer for keyword search.

Identifiers are kept whole *and* split into their words, so an exact identifier in a query matches
the exact identifier in code (rare, high weight), while a descriptive query ("password bearer")
still matches the pieces of ``OAuth2PasswordBearer``.
"""

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+")
_PART = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")


def tokenize_code(text: str) -> list[str]:
    """Lowercased tokens: each identifier whole, plus its snake_case / CamelCase parts.

    ``solve_dependencies`` -> ``solve_dependencies``, ``solve``, ``dependencies``.
    ``OAuth2PasswordBearer`` -> ``oauth2passwordbearer``, ``auth``, ``password``, ``bearer``.
    Parts shorter than two characters (and bare digits inside identifiers) are dropped as noise.
    """
    tokens: list[str] = []
    for word in _WORD.findall(text):
        whole = word.lower()
        if len(whole) < 2:
            continue
        tokens.append(whole)
        parts = [p.lower() for p in _PART.findall(word.replace("_", " "))]
        parts = [p for p in parts if len(p) >= 2 and not p.isdigit()]
        if parts != [whole]:
            tokens.extend(parts)
    return tokens
