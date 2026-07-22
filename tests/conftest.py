"""Shared fixtures. Everything here is synthetic — no model downloads, no audio files."""

from __future__ import annotations

import numpy as np
import pytest

from papagaio.config import PapagaioConfig
from papagaio.types import Segment, Transcript, Word
from papagaio.utils.audio_io import AudioBuffer

SAMPLE_RATE = 16_000


@pytest.fixture
def config() -> PapagaioConfig:
    return PapagaioConfig()


def make_words(spec: list[tuple[str, float, float]], probability: float = 0.95) -> list[Word]:
    """Build a word list from ``(text, start, end)`` triples."""
    return [Word(text=t, start=s, end=e, probability=probability) for t, s, e in spec]


def make_transcript(words: list[Word], language: str = "pt", duration: float = 0.0) -> Transcript:
    if not words:
        return Transcript(segments=[], language=language, duration=duration)
    seg = Segment(
        start=words[0].start,
        end=words[-1].end,
        text=" ".join(w.text for w in words),
        words=words,
    )
    return Transcript(
        segments=[seg],
        language=language,
        duration=duration or words[-1].end,
    )


@pytest.fixture
def tone() -> AudioBuffer:
    """2 s of a 220 Hz tone at 16 kHz — a stand-in for voiced speech."""
    t = np.arange(0, 2.0, 1.0 / SAMPLE_RATE, dtype=np.float32)
    samples = (0.5 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)
    return AudioBuffer(samples=samples, sample_rate=SAMPLE_RATE)


@pytest.fixture
def speech_like() -> AudioBuffer:
    """Alternating 0.4 s tone bursts and 0.3 s near-silence, 3 bursts total.

    Gives the VAD and planner something with real onsets and gaps to find.
    """
    sr = SAMPLE_RATE
    pieces = []
    for i in range(3):
        t = np.arange(0, 0.4, 1.0 / sr, dtype=np.float32)
        f0 = 180.0 + 20.0 * i
        burst = 0.4 * np.sin(2 * np.pi * f0 * t)
        # A little envelope so bursts don't start with a step discontinuity.
        ramp = min(len(burst) // 10, 400)
        burst[:ramp] *= np.linspace(0, 1, ramp)
        burst[-ramp:] *= np.linspace(1, 0, ramp)
        pieces.append(burst.astype(np.float32))
        pieces.append(np.zeros(int(0.3 * sr), dtype=np.float32) + 1e-4)
    return AudioBuffer(samples=np.concatenate(pieces), sample_rate=sr)
