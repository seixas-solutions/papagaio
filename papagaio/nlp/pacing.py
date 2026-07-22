"""Pause and speaking-rate analysis.

Two rhythm problems, opposite in sign:

* **long silences** — dead air that should be shortened, but never removed
  entirely: a clause boundary with zero pause sounds rushed and unnatural.
* **fast speech** — bursts above a comfortable syllable rate, which get slowed
  by the time-stretcher rather than cut.

Syllable counting is a vowel-group heuristic. It is approximate, but rate
detection only needs to rank segments against a threshold, not to be exact.
"""

from __future__ import annotations

import re

from ..config import DetectionConfig
from ..types import Disfluency, DisfluencyKind, Word
from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["detect_long_silences", "detect_fast_speech", "count_syllables", "speaking_rate"]

_VOWEL_GROUP = re.compile(r"[aeiouáàâãéêíóôõúüy]+", re.IGNORECASE)
# pt-BR diphthongs/hiatuses that the naive vowel-group count over- or under-shoots.
_DIPHTHONGS = re.compile(r"(ai|ei|oi|ui|au|eu|ou|iu|ão|ãe|õe)", re.IGNORECASE)


def count_syllables(text: str) -> int:
    """Approximate syllable count for pt/en text."""
    word = "".join(ch for ch in text.lower() if ch.isalpha() or ch in "áàâãéêíóôõúüç")
    if not word:
        return 0
    groups = _VOWEL_GROUP.findall(word)
    count = len(groups)
    # A vowel group covering a diphthong is one syllable, not two — the regex
    # already merges adjacent vowels, so only correct silent trailing 'e' (en).
    if count > 1 and word.endswith("e") and not word.endswith(("le", "ee")):
        count -= 1
    return max(1, count)


def speaking_rate(words: list[Word]) -> float:
    """Syllables per second over a word span, excluding inter-word silence.

    Silence is excluded deliberately: a speaker who pauses often is not speaking
    *fast*, and including pauses would mask genuine bursts.
    """
    if not words:
        return 0.0
    syllables = sum(count_syllables(w.text) for w in words)
    voiced = sum(w.duration for w in words)
    if voiced <= 0:
        return 0.0
    return syllables / voiced


def detect_long_silences(
    words: list[Word],
    config: DetectionConfig,
    total_duration: float = 0.0,
) -> list[Disfluency]:
    """Find pauses longer than ``config.max_silence``.

    The reported span is the *excess* portion only — the part that will actually
    be cut — leaving ``target_silence`` of the original pause in place.
    """
    if not config.trim_silences or len(words) < 2:
        return []

    found: list[Disfluency] = []
    for i in range(1, len(words)):
        gap_start = words[i - 1].end
        gap_end = words[i].start
        gap = gap_end - gap_start
        if gap <= config.max_silence:
            continue

        excess = gap - config.target_silence
        if excess <= 0:
            continue
        # Trim from the middle so the breath after the previous word and the
        # onset of the next both survive.
        centre = (gap_start + gap_end) / 2.0
        cut_start = centre - excess / 2.0
        cut_end = centre + excess / 2.0

        found.append(
            Disfluency(
                kind=DisfluencyKind.LONG_SILENCE,
                start=cut_start,
                end=cut_end,
                text="",
                confidence=0.95,
                reason=f"{gap:.2f}s pause shortened to {config.target_silence:.2f}s",
                meta={"original_gap": round(gap, 3), "after": words[i].text.strip()},
            )
        )

    # Leading and trailing dead air.
    if words and words[0].start > config.max_silence:
        found.append(
            Disfluency(
                kind=DisfluencyKind.LONG_SILENCE,
                start=0.0,
                end=max(0.0, words[0].start - config.target_silence),
                confidence=0.95,
                reason="leading silence trimmed",
            )
        )
    if total_duration and words and total_duration - words[-1].end > config.max_silence:
        found.append(
            Disfluency(
                kind=DisfluencyKind.LONG_SILENCE,
                start=words[-1].end + config.target_silence,
                end=total_duration,
                confidence=0.95,
                reason="trailing silence trimmed",
            )
        )

    log.debug("silences: %d over-long pauses", len(found))
    return found


def detect_fast_speech(words: list[Word], config: DetectionConfig) -> list[Disfluency]:
    """Find contiguous runs spoken above the comfortable syllable rate.

    Runs are grown greedily from any word that individually exceeds the
    threshold, then re-scored as a whole — single fast words are common and
    unremarkable, sustained fast delivery is what needs slowing.
    """
    if not config.fix_fast_speech or not words:
        return []

    found: list[Disfluency] = []
    i = 0
    while i < len(words):
        if speaking_rate([words[i]]) <= config.max_syllables_per_second:
            i += 1
            continue

        j = i + 1
        while j < len(words):
            gap = words[j].start - words[j - 1].end
            if gap > 0.35:  # a real pause ends the burst
                break
            if speaking_rate(words[i : j + 1]) <= config.max_syllables_per_second * 0.95:
                break
            j += 1

        run = words[i:j]
        span = run[-1].end - run[0].start if run else 0.0
        rate = speaking_rate(run)
        if span >= config.min_fast_segment and rate > config.max_syllables_per_second:
            found.append(
                Disfluency(
                    kind=DisfluencyKind.FAST_SPEECH,
                    start=run[0].start,
                    end=run[-1].end,
                    text=" ".join(w.text.strip() for w in run),
                    confidence=min(0.95, (rate / config.max_syllables_per_second) - 0.05),
                    reason=f"{rate:.1f} syl/s exceeds {config.max_syllables_per_second:.1f}",
                    meta={
                        "rate": round(rate, 2),
                        "target_rate": config.target_syllables_per_second,
                    },
                )
            )
        i = max(j, i + 1)

    log.debug("pacing: %d fast segments", len(found))
    return found
