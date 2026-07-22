"""Backend-agnostic ASR interface.

Papagaio's detection stages only ever see a :class:`~papagaio.types.Transcript`,
so swapping mlx-whisper for faster-whisper (or a future forced aligner) is a
one-line change in the config.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from ..config import ASRConfig
from ..types import Segment, Transcript, Word
from ..utils.audio_io import AudioBuffer

__all__ = ["ASRBackend", "normalize_whisper_result"]


class ASRBackend(ABC):
    """Contract every transcription backend must satisfy."""

    name: str = "base"

    def __init__(self, config: ASRConfig) -> None:
        self.config = config

    @abstractmethod
    def is_available(self) -> bool:
        """True when this backend's dependencies are importable on this machine."""

    @abstractmethod
    def transcribe(self, audio: str | Path | AudioBuffer) -> Transcript:
        """Produce a word-aligned transcript of `audio`."""

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} model={self.config.model!r}>"


def normalize_whisper_result(result: dict, model: str, duration: float) -> Transcript:
    """Convert a Whisper-shaped dict into a :class:`Transcript`.

    Both mlx-whisper and openai-whisper emit ``{"segments": [{"words": [...]}]}``
    with ``word``/``start``/``end``/``probability`` keys, so one adapter covers
    the whole family. Segments missing word timestamps fall back to evenly
    distributing the segment span across its tokens, which keeps downstream code
    from having to special-case ``words == []``.
    """
    segments: list[Segment] = []

    for raw_seg in result.get("segments", []):
        seg_start = float(raw_seg.get("start", 0.0))
        seg_end = float(raw_seg.get("end", seg_start))
        seg_text = str(raw_seg.get("text", ""))

        raw_words = raw_seg.get("words") or []
        words: list[Word] = []
        for rw in raw_words:
            text = rw.get("word", rw.get("text", ""))
            if not text.strip():
                continue
            words.append(
                Word(
                    text=text,
                    start=float(rw.get("start", seg_start)),
                    end=float(rw.get("end", seg_end)),
                    probability=float(rw.get("probability", rw.get("confidence", 1.0))),
                )
            )

        if not words and seg_text.strip():
            words = _synthesize_word_times(seg_text, seg_start, seg_end)

        segments.append(Segment(start=seg_start, end=seg_end, text=seg_text, words=words))

    return Transcript(
        segments=segments,
        language=result.get("language", "unknown"),
        duration=duration,
        model=model,
    )


def _synthesize_word_times(text: str, start: float, end: float) -> list[Word]:
    """Fallback alignment: distribute a segment's span proportionally to word length.

    Only used when the backend returned no word timestamps. Accuracy is poor —
    detections built on these words carry a reduced confidence downstream.
    """
    tokens = [t for t in text.split() if t]
    if not tokens:
        return []
    total_chars = sum(len(t) for t in tokens) or 1
    span = max(0.0, end - start)
    words: list[Word] = []
    cursor = start
    for tok in tokens:
        dur = span * (len(tok) / total_chars)
        words.append(Word(text=tok, start=cursor, end=cursor + dur, probability=0.5))
        cursor += dur
    return words
