"""Post-ASR timestamp hygiene.

Whisper's word timestamps come from cross-attention DTW and are good but not
perfect: they overlap, run backwards, or extend a word into the following
silence. Since Papagaio *cuts audio* at those boundaries, a 50 ms error is the
difference between a clean splice and a clipped consonant. Everything here runs
before detection so all downstream stages see a monotonic, non-overlapping,
energy-consistent word sequence.
"""

from __future__ import annotations

import numpy as np

from ..types import Transcript, Word
from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["sanitize_timestamps", "refine_boundaries_with_energy", "word_gaps"]

_MIN_WORD_DURATION = 0.02  # 20 ms — shorter than any real syllable nucleus


def sanitize_timestamps(transcript: Transcript, max_word_duration: float = 3.0) -> Transcript:
    """Force word timings to be monotonic, positive and non-overlapping.

    Mutates and returns `transcript`. Overlaps are resolved by splitting the
    difference between the two words rather than trusting either boundary.
    """
    fixed_overlaps = 0
    fixed_reversed = 0

    for seg in transcript.segments:
        words = seg.words
        for i, w in enumerate(words):
            if w.end < w.start:
                w.start, w.end = w.end, w.start
                fixed_reversed += 1
            if w.duration < _MIN_WORD_DURATION:
                w.end = w.start + _MIN_WORD_DURATION
            # A multi-second "word" means the aligner lost the plot; clamp it so
            # a bad boundary can't swallow neighbouring speech during a cut.
            if w.duration > max_word_duration:
                w.end = w.start + max_word_duration

            if i > 0:
                prev = words[i - 1]
                if w.start < prev.end:
                    midpoint = (prev.end + w.start) / 2.0
                    prev.end = max(prev.start + _MIN_WORD_DURATION, midpoint)
                    w.start = max(prev.end, min(w.start, w.end - _MIN_WORD_DURATION))
                    fixed_overlaps += 1

        if words:
            seg.start = min(seg.start, words[0].start)
            seg.end = max(seg.end, words[-1].end)

    # Segment-level monotonicity (Whisper occasionally emits out-of-order segments).
    transcript.segments.sort(key=lambda s: s.start)

    if fixed_overlaps or fixed_reversed:
        log.debug(
            "timestamp hygiene: %d overlaps, %d reversed spans corrected",
            fixed_overlaps,
            fixed_reversed,
        )
    return transcript


def refine_boundaries_with_energy(
    transcript: Transcript,
    samples: np.ndarray,
    sample_rate: int,
    search_ms: float = 60.0,
    frame_ms: float = 5.0,
) -> Transcript:
    """Nudge word boundaries toward the nearest local energy minimum.

    Cutting at a low-energy instant is what makes a splice inaudible. We only
    search ±`search_ms` so a boundary can be tightened without being relocated
    onto a different word.
    """
    if samples.ndim > 1:
        samples = samples.mean(axis=1)

    frame = max(1, int(sample_rate * frame_ms / 1000.0))
    # RMS envelope on a coarse grid — plenty for finding a dip, cheap to compute.
    n_frames = len(samples) // frame
    if n_frames < 3:
        return transcript
    trimmed = samples[: n_frames * frame].reshape(n_frames, frame)
    envelope = np.sqrt(np.mean(trimmed.astype(np.float64) ** 2, axis=1))

    search_frames = max(1, int(search_ms / frame_ms))

    def snap(t: float) -> float:
        idx = int(t * sample_rate / frame)
        lo = max(0, idx - search_frames)
        hi = min(n_frames, idx + search_frames + 1)
        if hi <= lo:
            return t
        best = lo + int(np.argmin(envelope[lo:hi]))
        return best * frame / sample_rate

    for seg in transcript.segments:
        for w in seg.words:
            new_start = snap(w.start)
            new_end = snap(w.end)
            if new_end - new_start >= _MIN_WORD_DURATION:
                w.start, w.end = new_start, new_end

    return sanitize_timestamps(transcript)


def word_gaps(words: list[Word]) -> list[tuple[float, float, int]]:
    """Silence intervals between consecutive words.

    Returns ``(gap_start, gap_end, index_of_following_word)`` triples, so callers
    can attribute a pause to the word that follows it.
    """
    gaps: list[tuple[float, float, int]] = []
    for i in range(1, len(words)):
        start, end = words[i - 1].end, words[i].start
        if end > start:
            gaps.append((start, end, i))
    return gaps
