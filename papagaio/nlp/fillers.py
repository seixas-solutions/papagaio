"""Filler-word detection.

Matching is greedy and longest-first over the normalized word sequence, so
"tipo assim" is consumed as one detection rather than as "tipo" + "assim".

Hesitation-tier hits are reported at full confidence. Discourse-tier hits must
clear a contextual bar before they are reported at all — see
:func:`_discourse_evidence`.
"""

from __future__ import annotations

from ..config import DetectionConfig
from ..types import Disfluency, DisfluencyKind, Word
from ..utils.logger import get_logger
from .lexicons import FillerLexicon, get_lexicon

log = get_logger(__name__)

__all__ = ["detect_fillers", "build_lexicon"]

# A drawled homograph ("éééé", "liiike") runs far longer than its lexical twin.
_DRAWL_DURATION = 0.28
# Silence on either side that marks a word as parenthetical rather than syntactic.
_PAUSE_EVIDENCE = 0.20
# Largest internal pause a multi-word set phrase may contain and still be one unit.
_PHRASE_MAX_INTERNAL_GAP = 0.30


def build_lexicon(config: DetectionConfig, detected_language: str | None = None) -> FillerLexicon:
    """Resolve the effective lexicon for a run.

    The ASR-detected language wins over the configured list when it is one we
    have a lexicon for — transcribing English audio with the pt+en union would
    otherwise expose it to Portuguese-only entries.
    """
    languages = config.filler_languages
    if detected_language:
        code = detected_language.lower().split("-")[0]
        if code in {"pt", "en"}:
            languages = [code]
    base = get_lexicon(languages)
    return base.merged_with(
        extra=set(config.extra_fillers),
        protected=set(config.protected_words),
    )


def detect_fillers(
    words: list[Word],
    config: DetectionConfig,
    lexicon: FillerLexicon | None = None,
) -> list[Disfluency]:
    """Find filler words and phrases in a flat, time-ordered word list."""
    if not config.remove_fillers or not words:
        return []

    lex = lexicon or build_lexicon(config)
    max_span = min(lex.max_phrase_len, 5)
    normalized = [w.normalized() for w in words]

    found: list[Disfluency] = []
    i = 0
    while i < len(words):
        match = _longest_match(words, normalized, i, max_span, lex)
        if match is None:
            i += 1
            continue

        span, tier = match
        group = words[i : i + span]
        start, end = group[0].start, group[-1].end

        # A "filler" spanning seconds is almost always a misalignment, not a tic.
        if end - start > config.max_filler_duration:
            i += 1
            continue

        if tier == "discourse":
            evidence = _discourse_evidence(words, i, i + span)
            if not evidence:
                i += 1
                continue
            confidence = min(0.9, 0.5 + 0.2 * len(evidence))
            reason = f"discourse filler ({', '.join(evidence)})"
        else:
            confidence = 0.98
            reason = "non-lexical hesitation"

        found.append(
            Disfluency(
                kind=DisfluencyKind.FILLER,
                start=start,
                end=end,
                text=" ".join(w.text.strip() for w in group),
                confidence=confidence,
                reason=reason,
                meta={"tier": tier, "n_words": span},
            )
        )
        i += span

    log.debug("fillers: %d detections over %d words", len(found), len(words))
    return found


def _longest_match(
    words: list[Word],
    normalized: list[str],
    start: int,
    max_span: int,
    lex: FillerLexicon,
) -> tuple[int, str] | None:
    """Longest lexicon phrase starting at `start`, as ``(span, tier)``.

    A multi-word entry is a *fixed expression*, so it may only match words that
    were actually spoken together. Without this check, "aí ⟨0.4 s⟩ tipo" would
    match the set phrase "aí tipo" and drag an unrelated "aí" into the cut.
    """
    limit = min(max_span, len(normalized) - start)
    for span in range(limit, 0, -1):
        phrase = " ".join(normalized[start : start + span]).strip()
        if not phrase:
            continue
        if span > 1 and not _spoken_contiguously(words, start, start + span):
            continue
        tier = lex.classify(phrase)
        if tier is not None:
            return span, tier
    return None


def _spoken_contiguously(words: list[Word], start: int, end: int) -> bool:
    """True if no internal gap in ``words[start:end]`` exceeds a syllable's worth."""
    return all(
        words[i].start - words[i - 1].end <= _PHRASE_MAX_INTERNAL_GAP
        for i in range(start + 1, end)
    )


def _discourse_evidence(words: list[Word], start: int, end: int) -> list[str]:
    """Reasons to believe a real word is being used as a tic.

    Returns the list of signals found; an empty list means "leave it alone".
    Requiring at least one signal is what keeps "um tipo de café" intact while
    still catching "e aí, tipo, sabe".
    """
    evidence: list[str] = []
    group = words[start:end]
    duration = group[-1].end - group[0].start

    # 1. Drawled delivery — the single strongest signal for "é" / "like".
    if len(group) == 1 and duration >= _DRAWL_DURATION:
        evidence.append("drawled")

    # 2. Flanked by silence: spoken parenthetically rather than inside a phrase.
    pause_before = group[0].start - words[start - 1].end if start > 0 else _PAUSE_EVIDENCE
    pause_after = words[end].start - group[-1].end if end < len(words) else _PAUSE_EVIDENCE
    if pause_before >= _PAUSE_EVIDENCE and pause_after >= _PAUSE_EVIDENCE:
        evidence.append("pause-flanked")
    elif pause_before >= _PAUSE_EVIDENCE * 2 or pause_after >= _PAUSE_EVIDENCE * 2:
        evidence.append("long-pause-adjacent")

    # 3. Bracketed by commas in the ASR's own punctuation — Whisper is decent at
    #    marking parentheticals, and a comma pair is exactly that.
    before_punct = words[start - 1].text.strip().endswith(",") if start > 0 else False
    after_punct = group[-1].text.strip().endswith(",")
    if before_punct and after_punct:
        evidence.append("comma-bracketed")

    # 4. Immediately repeated ("tipo, tipo") — nobody says that deliberately.
    if end < len(words) and words[end].normalized() == group[0].normalized():
        evidence.append("repeated")

    # 5. Low ASR confidence: the model itself was unsure it was a real word.
    if all(w.probability < 0.55 for w in group):
        evidence.append("low-asr-confidence")

    return evidence
