"""Text helpers shared across modules."""

import re

# Python's tokenizer (and therefore ``ast`` line numbers) only treats \n, \r\n and \r as line
# breaks. ``str.splitlines`` also splits on form feed, \x1c-\x1e, \x85,   and  , which
# would make our line numbers disagree with ``ast`` and with editors' "go to line".
_LINE_BREAK = re.compile(r"\r\n|\n|\r")


def split_lines(text: str) -> list[str]:
    """Split ``text`` into lines, keeping line endings, using Python's line-break rules.

    ``"".join(split_lines(text)) == text`` always holds, and line ``i`` (0-based) is source
    line ``i + 1``.
    """
    lines: list[str] = []
    pos = 0
    for match in _LINE_BREAK.finditer(text):
        lines.append(text[pos : match.end()])
        pos = match.end()
    if pos < len(text):
        lines.append(text[pos:])
    return lines


def estimate_tokens(text: str) -> int:
    """Rough token count (~4 characters per token). A heuristic, not a tokenizer: good enough to
    keep prompts inside a budget; do not use it for cost accounting (use API usage numbers)."""
    return (len(text) + 3) // 4
