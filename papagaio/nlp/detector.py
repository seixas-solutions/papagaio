"""Detection orchestration: transcript in, ranked disfluency list out."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..config import DetectionConfig
from ..types import CUT_KINDS, Disfluency, DisfluencyKind, Transcript
from ..utils.logger import get_logger
from .fillers import build_lexicon, detect_fillers
from .pacing import detect_fast_speech, detect_long_silences
from .repetitions import detect_repetitions

log = get_logger(__name__)

__all__ = ["DisfluencyReport", "DisfluencyDetector"]


@dataclass(slots=True)
class DisfluencyReport:
    """Everything the detection stage found, plus summary statistics."""

    items: list[Disfluency] = field(default_factory=list)
    language: str = "unknown"
    source_duration: float = 0.0

    def by_kind(self, kind: DisfluencyKind) -> list[Disfluency]:
        return [d for d in self.items if d.kind is kind]

    @property
    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for d in self.items:
            out[d.kind.value] = out.get(d.kind.value, 0) + 1
        return out

    @property
    def removable_duration(self) -> float:
        """Seconds that would disappear if every cut-type detection is applied.

        FAST_SPEECH becomes a stretch (it adds time) and LOW_CONFIDENCE is
        advisory, so neither counts here.
        """
        return sum(d.duration for d in self.items if d.kind in CUT_KINDS)

    def to_dict(self) -> dict[str, Any]:
        return {
            "language": self.language,
            "source_duration": round(self.source_duration, 3),
            "counts": self.counts,
            "removable_duration": round(self.removable_duration, 3),
            "items": [d.to_dict() for d in self.items],
        }


class DisfluencyDetector:
    """Runs every detector over a transcript and reconciles the results."""

    def __init__(self, config: DetectionConfig) -> None:
        self.config = config

    def detect(self, transcript: Transcript) -> DisfluencyReport:
        words = transcript.words
        if not words:
            log.warning("transcript has no aligned words — nothing to detect")
            return DisfluencyReport(
                language=transcript.language, source_duration=transcript.duration
            )

        lexicon = build_lexicon(self.config, transcript.language)
        log.debug("using filler lexicon: %s", lexicon.language)

        items: list[Disfluency] = []
        items += detect_fillers(words, self.config, lexicon)
        items += detect_repetitions(words, self.config)
        items += detect_long_silences(words, self.config, transcript.duration)
        items += detect_fast_speech(words, self.config)
        if self.config.flag_low_confidence:
            items += self._detect_low_confidence(transcript)

        items = self._resolve_conflicts(items)
        items.sort(key=lambda d: d.start)

        report = DisfluencyReport(
            items=items,
            language=transcript.language,
            source_duration=transcript.duration,
        )
        log.info(
            "detected %d disfluencies (%s), %.2fs removable",
            len(items),
            ", ".join(f"{k}={v}" for k, v in sorted(report.counts.items())) or "none",
            report.removable_duration,
        )
        return report

    def _detect_low_confidence(self, transcript: Transcript) -> list[Disfluency]:
        """Flag words the ASR itself doubted.

        These are *reported only*, never cut: low confidence usually means
        mumbled or clipped delivery, which is a candidate for future re-synthesis
        (see ROADMAP phase 4), not for deletion.
        """
        threshold = self.config.low_confidence_threshold
        return [
            Disfluency(
                kind=DisfluencyKind.LOW_CONFIDENCE,
                start=w.start,
                end=w.end,
                text=w.text.strip(),
                confidence=1.0 - w.probability,
                reason=f"ASR probability {w.probability:.2f} < {threshold:.2f}",
                meta={"probability": round(w.probability, 4), "advisory": True},
            )
            for w in transcript.words
            if w.probability < threshold
        ]

    def _resolve_conflicts(self, items: list[Disfluency]) -> list[Disfluency]:
        """Drop lower-priority detections that overlap a higher-priority one.

        Advisory kinds (LOW_CONFIDENCE) never suppress anything and are never
        suppressed — they annotate rather than edit.
        """
        priority = {
            DisfluencyKind.STUTTER: 5,
            DisfluencyKind.FILLER: 4,
            DisfluencyKind.REPETITION: 3,
            DisfluencyKind.FALSE_START: 2,
            DisfluencyKind.LONG_SILENCE: 1,
            DisfluencyKind.FAST_SPEECH: 0,
        }
        advisory = [d for d in items if d.kind is DisfluencyKind.LOW_CONFIDENCE]
        editable = [d for d in items if d.kind is not DisfluencyKind.LOW_CONFIDENCE]

        editable.sort(key=lambda d: (d.start, -priority.get(d.kind, 0), -d.confidence))
        kept: list[Disfluency] = []
        for d in editable:
            clash = next((k for k in kept if k.start < d.end and d.start < k.end), None)
            if clash is None:
                kept.append(d)
                continue
            if priority.get(d.kind, 0) > priority.get(clash.kind, 0):
                kept[kept.index(clash)] = d

        return kept + advisory
