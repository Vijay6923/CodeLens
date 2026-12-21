"""Structure-aware chunking (strategies C and D): chunks follow Python's definitions.

The file is tiled into *units* using the parser's body spans, so every non-blank line belongs to
exactly one chunk: no gaps, no overlaps, and nested functions are never duplicated (they stay
inside their parent's chunk).

* granularity ``function``: each top-level function and each method is a unit; a class
  contributes a header unit (class line, docstring, class attributes) plus one unit per member;
  top-level code between definitions becomes ``module`` units. Comment lines directly above a
  definition travel with it.
* granularity ``class``: a class that fits in ``max_chars`` is one unit (header and methods
  together). A larger class is decomposed as above and its small neighbouring units are packed
  together up to ``max_chars``. Top-level functions stay individual units.

A unit longer than ``max_chars`` is split into parts, preferring cuts just before a statement and
falling back to a line boundary (e.g. inside a 400-line parameter list). A file that cannot be
parsed is split into plain line windows so it is not lost.
"""

from dataclasses import dataclass
from typing import Literal

from codelens.chunking.base import Chunk, make_chunk_id
from codelens.ingestion.models import SourceFile
from codelens.parsing import BodySpan, CodeEntity, parse_module
from codelens.text import split_lines

Granularity = Literal["function", "class"]


@dataclass(frozen=True)
class _Unit:
    start: int  # 1-based inclusive
    end: int
    kind: str
    entity: CodeEntity | None
    boundaries: tuple[int, ...] = ()  # preferred cut lines (statement starts) inside the unit


def _is_blank(lines: list[str], line_no: int) -> bool:
    return not lines[line_no - 1].strip()


def _first_nonblank(lines: list[str], lo: int, hi: int) -> int:
    """First non-blank line in [lo, hi]; ``hi`` if there is none."""
    return next((i for i in range(lo, hi + 1) if not _is_blank(lines, i)), hi)


def _trim_end(lines: list[str], start: int, end: int) -> int:
    while end > start and _is_blank(lines, end):
        end -= 1
    return end


def _chars(lines: list[str], start: int, end: int) -> int:
    return sum(len(line) for line in lines[start - 1 : end])


def _split_range(
    lines: list[str], start: int, end: int, max_chars: int, boundaries: tuple[int, ...]
) -> list[tuple[int, int]]:
    """Split [start, end] into pieces of at most ``max_chars`` (a single longer line stays whole).

    Within a full window, prefer ending the piece just before a statement start if that keeps
    at least half the window; otherwise cut at the window edge.
    """
    pieces: list[tuple[int, int]] = []
    s = start
    while s <= end:
        e, size = s, 0
        while e <= end and (e == s or size + len(lines[e - 1]) <= max_chars):
            size += len(lines[e - 1])
            e += 1
        last = e - 1
        if last < end:
            half = s + (last - s + 1) // 2
            cuts = [b for b in boundaries if half <= b <= last + 1 and b > s]
            if cuts:
                last = max(cuts) - 1
        first, final = _first_nonblank(lines, s, last), _trim_end(lines, s, last)
        if not _is_blank(lines, final):
            pieces.append((first, final))
        s = last + 1
    return pieces


class AstChunker:
    """See the module docstring. Stateless: safe to reuse across files."""

    def __init__(self, granularity: Granularity = "function", max_chars: int = 1500) -> None:
        if granularity not in ("function", "class"):
            raise ValueError("granularity must be 'function' or 'class'")
        if max_chars <= 0:
            raise ValueError("max_chars must be positive")
        self.granularity = granularity
        self.max_chars = max_chars
        self.name = f"ast-{granularity}"

    def chunk_file(self, file: SourceFile) -> list[Chunk]:
        lines = split_lines(file.content)
        if not any(line.strip() for line in lines):
            return []
        parsed = parse_module(file)
        if parsed.error is not None:
            first = _first_nonblank(lines, 1, len(lines))
            units = [_Unit(first, _trim_end(lines, first, len(lines)), "unparsed", None)]
        else:
            # Start lines (decorators included) are unique per definition: they identify entities.
            entities = {e.start_line: e for e in parsed.entities if not e.nested}
            units = self._module_units(parsed.body, entities, lines)

        chunks: list[Chunk] = []
        for unit in units:
            pieces = _split_range(lines, unit.start, unit.end, self.max_chars, unit.boundaries)
            for number, (start, end) in enumerate(pieces, start=1):
                entity = unit.entity
                chunks.append(
                    Chunk(
                        chunk_id=make_chunk_id(self.name, file.relative_path, start, end),
                        strategy=self.name,
                        file_path=file.relative_path,
                        start_line=start,
                        end_line=end,
                        text="".join(lines[start - 1 : end]),
                        entity_type=unit.kind,
                        entity_name=entity.qualified_name if entity else None,
                        parent=entity.parent if entity else None,
                        signature=entity.signature if entity else None,
                        part=number if len(pieces) > 1 else None,
                        part_count=len(pieces) if len(pieces) > 1 else None,
                    )
                )
        return chunks

    # -- unit construction ----------------------------------------------------------------

    @staticmethod
    def _runs(
        spans: tuple[BodySpan, ...], lines: list[str], floor: int
    ) -> list[tuple[str, int, int, tuple[BodySpan, ...]]]:
        """Group body spans into runs: one per definition, one per stretch of plain statements.

        Blank lines between runs are dropped; comment lines stay with the run that follows them.
        """
        runs: list[tuple[str, int, int, tuple[BodySpan, ...]]] = []
        assigned = floor
        pending: list[BodySpan] = []
        pending_start = 0

        def flush() -> None:
            if pending:
                runs.append(("stmt", pending_start, pending[-1].end, tuple(pending)))
                pending.clear()

        for span in spans:
            lead = _first_nonblank(lines, assigned + 1, span.start)
            if span.kind == "def":
                flush()
                runs.append(("def", lead, span.end, (span,)))
            else:
                if not pending:
                    pending_start = lead
                pending.append(span)
            assigned = span.end
        flush()
        return runs

    def _module_units(
        self, body: tuple[BodySpan, ...], entities: dict[int, CodeEntity], lines: list[str]
    ) -> list[_Unit]:
        units: list[_Unit] = []
        runs = self._runs(body, lines, floor=0)
        for kind, start, end, spans in runs:
            if kind == "stmt":
                units.append(_Unit(start, end, "module", None, tuple(sp.start for sp in spans)))
            else:
                units.extend(
                    self._definition_units(entities[spans[0].start], start, entities, lines)
                )
        last_end = runs[-1][2] if runs else 0
        if any(not _is_blank(lines, i) for i in range(last_end + 1, len(lines) + 1)):
            tail = _first_nonblank(lines, last_end + 1, len(lines))  # trailing comments
            units.append(_Unit(tail, _trim_end(lines, tail, len(lines)), "module", None))
        return units

    def _definition_units(
        self, entity: CodeEntity, lead: int, entities: dict[int, CodeEntity], lines: list[str]
    ) -> list[_Unit]:
        if entity.kind != "class":
            boundaries = tuple(sp.start for sp in entity.body)
            return [_Unit(lead, entity.end_line, entity.kind, entity, boundaries)]
        if self.granularity == "class" and _chars(lines, lead, entity.end_line) <= self.max_chars:
            return [_Unit(lead, entity.end_line, "class", entity)]
        units = self._class_units(entity, lead, entities, lines)
        return self._pack(units, entity, lines) if self.granularity == "class" else units

    def _class_units(
        self, entity: CodeEntity, lead: int, entities: dict[int, CodeEntity], lines: list[str]
    ) -> list[_Unit]:
        spans = entity.body
        runs = self._runs(spans, lines, floor=spans[0].start - 1 if spans else entity.end_line)
        first_def = next((i for i, run in enumerate(runs) if run[0] == "def"), None)
        if first_def is None:  # no members: the whole class is one unit
            return [_Unit(lead, entity.end_line, "class", entity, tuple(sp.start for sp in spans))]
        header_end = _trim_end(lines, lead, runs[first_def][1] - 1)
        header_starts = tuple(sp.start for run in runs[:first_def] for sp in run[3])
        units = [_Unit(lead, header_end, "class_header", entity, header_starts)]
        for kind, start, end, run_spans in runs[first_def:]:
            if kind == "stmt":
                starts = tuple(sp.start for sp in run_spans)
                units.append(_Unit(start, end, "class_body", entity, starts))
            else:
                member = entities[run_spans[0].start]
                units.extend(self._definition_units(member, start, entities, lines))
        return units

    def _pack(self, units: list[_Unit], entity: CodeEntity, lines: list[str]) -> list[_Unit]:
        """Merge consecutive small units of one class into chunks of at most ``max_chars``."""
        packed: list[_Unit] = []
        group: list[_Unit] = []

        def flush() -> None:
            if len(group) == 1:
                packed.append(group[0])
            elif group:
                packed.append(_Unit(group[0].start, group[-1].end, "class_part", entity))
            group.clear()

        for unit in units:
            if _chars(lines, unit.start, unit.end) > self.max_chars:
                flush()
                packed.append(unit)
            elif group and _chars(lines, group[0].start, unit.end) > self.max_chars:
                flush()
                group.append(unit)
            else:
                group.append(unit)
        flush()
        return packed
