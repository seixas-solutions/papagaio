"""Core data structures shared across the ASR, NLP and audio stages.

Everything in Papagaio is expressed against the *original* audio timeline
(seconds, float). Only :mod:`papagaio.utils.timeline` knows how to project those
timestamps onto the edited output.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

__all__ = [
    "Word",
    "Segment",
    "Transcript",
    "DisfluencyKind",
    "CUT_KINDS",
    "Disfluency",
    "EditKind",
    "EditOp",
    "EditPlan",
]


@dataclass(slots=True)
class Word:
    """A single token with its alignment in the source audio."""

    text: str
    start: float
    end: float
    probability: float = 1.0

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def normalized(self) -> str:
        """Lowercased text stripped of punctuation, for lexicon matching."""
        import unicodedata

        cleaned = "".join(
            ch for ch in self.text.strip().lower() if ch.isalnum() or ch in "'-"
        )
        # Keep accents (they matter for pt-BR fillers like "né"), just normalize form.
        return unicodedata.normalize("NFC", cleaned)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "probability": round(self.probability, 4),
        }


@dataclass(slots=True)
class Segment:
    """A contiguous utterance, as produced by the ASR backend."""

    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "words": [w.to_dict() for w in self.words],
        }


@dataclass(slots=True)
class Transcript:
    """Full transcription result with word-level alignment."""

    segments: list[Segment]
    language: str = "unknown"
    duration: float = 0.0
    model: str = ""

    @property
    def words(self) -> list[Word]:
        """Flat, time-ordered view of every aligned word."""
        return [w for seg in self.segments for w in seg.words]

    @property
    def text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments).strip()

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "duration": round(self.duration, 3),
            "model": self.model,
            "text": self.text,
            "segments": [s.to_dict() for s in self.segments],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Transcript:
        segments = [
            Segment(
                start=float(s["start"]),
                end=float(s["end"]),
                text=s.get("text", ""),
                words=[
                    Word(
                        text=w["text"],
                        start=float(w["start"]),
                        end=float(w["end"]),
                        probability=float(w.get("probability", 1.0)),
                    )
                    for w in s.get("words", [])
                ],
            )
            for s in data.get("segments", [])
        ]
        return cls(
            segments=segments,
            language=data.get("language", "unknown"),
            duration=float(data.get("duration", 0.0)),
            model=data.get("model", ""),
        )


class DisfluencyKind(StrEnum):
    """Categories of speech flaw Papagaio knows how to react to."""

    FILLER = "filler"                 # "é", "tipo assim", "um", "like"
    REPETITION = "repetition"         # "the the cat"
    STUTTER = "stutter"               # "co- co- comida"
    FALSE_START = "false_start"       # abandoned clause, restarted
    LONG_SILENCE = "long_silence"     # awkward dead air
    FAST_SPEECH = "fast_speech"       # syllable rate above comfort threshold
    LOW_CONFIDENCE = "low_confidence" # ASR unsure — candidate for re-synthesis


#: Kinds that become a CUT. FAST_SPEECH becomes a STRETCH (it *adds* time) and
#: LOW_CONFIDENCE is advisory only — it is reported, never rendered.
CUT_KINDS: frozenset[DisfluencyKind] = frozenset(
    {
        DisfluencyKind.FILLER,
        DisfluencyKind.REPETITION,
        DisfluencyKind.STUTTER,
        DisfluencyKind.FALSE_START,
        DisfluencyKind.LONG_SILENCE,
    }
)


@dataclass(slots=True)
class Disfluency:
    """A detected flaw, located on the original timeline."""

    kind: DisfluencyKind
    start: float
    end: float
    text: str = ""
    confidence: float = 1.0
    reason: str = ""
    # Extra payload, e.g. measured syllables/sec for FAST_SPEECH.
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
            "confidence": round(self.confidence, 3),
            "reason": self.reason,
            "meta": self.meta,
        }


class EditKind(StrEnum):
    CUT = "cut"          # remove [start, end) entirely
    STRETCH = "stretch"  # time-scale [start, end) by `factor` (>1 = slower)


@dataclass(slots=True)
class EditOp:
    """A single, audio-level instruction on the original timeline."""

    kind: EditKind
    start: float
    end: float
    factor: float = 1.0
    source: DisfluencyKind | None = None
    reason: str = ""

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "factor": round(self.factor, 4),
            "source": self.source.value if self.source else None,
            "reason": self.reason,
        }


@dataclass(slots=True)
class EditPlan:
    """The complete, ordered set of edits to render.

    Operations are kept sorted by ``start`` and are guaranteed non-overlapping
    once :meth:`normalize` has run.
    """

    ops: list[EditOp] = field(default_factory=list)
    source_duration: float = 0.0

    def normalize(self) -> EditPlan:
        """Sort ops and resolve overlaps (CUT always wins over STRETCH)."""
        self.ops.sort(key=lambda o: (o.start, o.end))
        cuts = [o for o in self.ops if o.kind is EditKind.CUT]
        merged_cuts: list[EditOp] = []
        for op in cuts:
            if merged_cuts and op.start <= merged_cuts[-1].end:
                prev = merged_cuts[-1]
                prev.end = max(prev.end, op.end)
                if op.reason and op.reason not in prev.reason:
                    prev.reason = f"{prev.reason}; {op.reason}".strip("; ")
            else:
                merged_cuts.append(op)

        kept: list[EditOp] = list(merged_cuts)
        for op in self.ops:
            if op.kind is EditKind.CUT:
                continue
            # Drop stretches that collide with a cut rather than trying to split
            # them — the underlying material is going away anyway.
            if any(c.start < op.end and op.start < c.end for c in merged_cuts):
                continue
            kept.append(op)

        kept.sort(key=lambda o: (o.start, o.end))
        self.ops = kept
        return self

    @property
    def total_cut(self) -> float:
        return sum(o.duration for o in self.ops if o.kind is EditKind.CUT)

    def estimated_duration(self) -> float:
        """Output length in seconds, before crossfade shrinkage."""
        out = self.source_duration
        for op in self.ops:
            if op.kind is EditKind.CUT:
                out -= op.duration
            else:
                out += op.duration * (op.factor - 1.0)
        return max(0.0, out)

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_duration": round(self.source_duration, 3),
            "estimated_duration": round(self.estimated_duration(), 3),
            "total_cut": round(self.total_cut, 3),
            "ops": [o.to_dict() for o in self.ops],
        }
