"""Mapping between the original and edited timelines.

Once material is cut or stretched, every timestamp Papagaio produced during
analysis is stale. :class:`TimelineMap` is built from the same
:class:`~papagaio.types.EditPlan` the renderer consumes, so subtitles and the
post-edit transcript stay in sync with the rendered audio.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..types import EditKind, EditPlan, Segment, Transcript, Word

__all__ = ["TimelineMap", "remap_transcript"]


@dataclass(slots=True)
class _Span:
    """A piece of the original timeline and where it lands in the output."""

    src_start: float
    src_end: float
    dst_start: float
    scale: float  # output seconds per source second

    @property
    def dst_end(self) -> float:
        return self.dst_start + (self.src_end - self.src_start) * self.scale


class TimelineMap:
    """Piecewise-linear projection from source time to output time."""

    def __init__(self, plan: EditPlan) -> None:
        self._spans: list[_Span] = []
        self._cuts: list[tuple[float, float]] = []
        self._build(plan)

    def _build(self, plan: EditPlan) -> None:
        ops = sorted(plan.ops, key=lambda o: o.start)
        cursor_src = 0.0
        cursor_dst = 0.0

        for op in ops:
            if op.start > cursor_src:
                # Untouched material passes through 1:1.
                self._spans.append(_Span(cursor_src, op.start, cursor_dst, 1.0))
                cursor_dst += op.start - cursor_src
                cursor_src = op.start

            if op.kind is EditKind.CUT:
                self._cuts.append((op.start, op.end))
                cursor_src = max(cursor_src, op.end)
            else:
                self._spans.append(_Span(op.start, op.end, cursor_dst, op.factor))
                cursor_dst += (op.end - op.start) * op.factor
                cursor_src = op.end

        if cursor_src < plan.source_duration:
            self._spans.append(
                _Span(cursor_src, plan.source_duration, cursor_dst, 1.0)
            )

    @property
    def output_duration(self) -> float:
        return self._spans[-1].dst_end if self._spans else 0.0

    def is_removed(self, t: float) -> bool:
        """True if source time `t` falls inside a cut."""
        return any(s <= t < e for s, e in self._cuts)

    def to_output(self, t: float) -> float | None:
        """Project a source timestamp. Returns ``None`` if it was cut away."""
        for span in self._spans:
            if span.src_start <= t <= span.src_end:
                return span.dst_start + (t - span.src_start) * span.scale
        if self._spans and t > self._spans[-1].src_end:
            return self._spans[-1].dst_end
        return None

    def to_output_clamped(self, t: float) -> float:
        """Like :meth:`to_output` but snaps cut timestamps to the splice point."""
        mapped = self.to_output(t)
        if mapped is not None:
            return mapped
        # Inside a cut: land on the start of the next surviving span.
        for span in self._spans:
            if span.src_start >= t:
                return span.dst_start
        return self.output_duration


def remap_transcript(transcript: Transcript, plan: EditPlan) -> Transcript:
    """Rebuild `transcript` against the edited timeline, dropping cut words."""
    tmap = TimelineMap(plan)
    new_segments: list[Segment] = []

    for seg in transcript.segments:
        words: list[Word] = []
        for w in seg.words:
            mid = (w.start + w.end) / 2.0
            if tmap.is_removed(mid):
                continue
            start = tmap.to_output_clamped(w.start)
            end = tmap.to_output_clamped(w.end)
            if end <= start:
                end = start + 1e-3
            words.append(Word(text=w.text, start=start, end=end, probability=w.probability))

        if not words:
            continue
        new_segments.append(
            Segment(
                start=words[0].start,
                end=words[-1].end,
                text=" ".join(w.text.strip() for w in words).strip(),
                words=words,
            )
        )

    return Transcript(
        segments=new_segments,
        language=transcript.language,
        duration=tmap.output_duration,
        model=transcript.model,
    )
