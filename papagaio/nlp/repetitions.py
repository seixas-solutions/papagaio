"""Repetition and stutter detection.

Three distinct phenomena, all handled here because they share the same
"keep the last, cut the rest" repair:

* **stutter** — a truncated fragment preceding the full word: "co- co- comida".
* **repetition** — the same word said twice in a row: "the the cat".
* **false start** — an abandoned phrase restarted: "eu fui... eu fui na loja".

In every case the *final* occurrence is the one the speaker intended, so the
earlier ones become cut candidates.
"""

from __future__ import annotations

from ..config import DetectionConfig
from ..types import Disfluency, DisfluencyKind, Word
from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["detect_repetitions"]

# Words this short are function words whose repetition is often legitimate
# ("que que é isso" is idiomatic pt-BR), so they need a tighter gap to qualify.
_SHORT_WORD_LEN = 2

# Legitimate immediate repetitions — emphasis and idiom, not disfluency.
_ALLOWED_DOUBLES: set[str] = {
    "muito", "bem", "já", "quase", "só", "cada",       # pt: "muito muito bom"
    "very", "so", "no", "yes", "sim", "não",           # en/pt emphasis
    "ha", "haha",
}


def detect_repetitions(words: list[Word], config: DetectionConfig) -> list[Disfluency]:
    """Find stutters, immediate repetitions and phrase-level false starts."""
    if not config.remove_repetitions or len(words) < 2:
        return []

    found: list[Disfluency] = []
    found.extend(_detect_word_repeats(words, config))
    found.extend(_detect_stutter_fragments(words, config))
    found.extend(_detect_phrase_repeats(words, config))

    # A stutter fragment can also register as a word repeat; keep the higher
    # confidence detection for any given span.
    found = _dedupe_overlaps(found)
    log.debug("repetitions: %d detections", len(found))
    return found


def _detect_word_repeats(words: list[Word], config: DetectionConfig) -> list[Disfluency]:
    """Consecutive identical words — cut all but the last."""
    found: list[Disfluency] = []
    i = 0
    while i < len(words) - 1:
        token = words[i].normalized()
        if not token or token in _ALLOWED_DOUBLES:
            i += 1
            continue

        # Extend the run of identical tokens.
        j = i + 1
        while j < len(words) and words[j].normalized() == token:
            gap = words[j].start - words[j - 1].end
            max_gap = (
                config.repetition_max_gap / 2
                if len(token) <= _SHORT_WORD_LEN
                else config.repetition_max_gap
            )
            if gap > max_gap:
                break
            j += 1

        run = j - i
        if run > 1:
            # Keep words[j-1]; everything from i to j-2 goes.
            group = words[i : j - 1]
            found.append(
                Disfluency(
                    kind=DisfluencyKind.REPETITION,
                    start=group[0].start,
                    end=group[-1].end,
                    text=" ".join(w.text.strip() for w in group),
                    confidence=0.9 if len(token) > _SHORT_WORD_LEN else 0.7,
                    reason=f"word repeated {run}x",
                    meta={"token": token, "repeats": run},
                )
            )
            i = j
        else:
            i += 1
    return found


def _detect_stutter_fragments(words: list[Word], config: DetectionConfig) -> list[Disfluency]:
    """Truncated fragments preceding the completed word ("co- comida")."""
    found: list[Disfluency] = []
    for i in range(len(words) - 1):
        frag = words[i].normalized().rstrip("-")
        full = words[i + 1].normalized()
        if not frag or not full or frag == full:
            continue
        # The fragment must be a strict, shorter prefix of the next word.
        if len(frag) < config.stutter_min_prefix or len(frag) >= len(full):
            continue
        if not full.startswith(frag):
            continue
        gap = words[i + 1].start - words[i].end
        if gap > config.repetition_max_gap:
            continue

        # An explicit trailing hyphen from the ASR is strong evidence.
        explicit = words[i].text.strip().endswith(("-", "–", "—"))
        found.append(
            Disfluency(
                kind=DisfluencyKind.STUTTER,
                start=words[i].start,
                end=words[i].end,
                text=words[i].text.strip(),
                confidence=0.95 if explicit else 0.75,
                reason=f"fragment of following word {words[i + 1].text.strip()!r}",
                meta={"fragment": frag, "completed": full},
            )
        )
    return found


def _detect_phrase_repeats(words: list[Word], config: DetectionConfig) -> list[Disfluency]:
    """Repeated n-grams: "eu fui, eu fui na loja" → cut the first "eu fui"."""
    found: list[Disfluency] = []
    tokens = [w.normalized() for w in words]
    n = len(words)
    i = 0
    while i < n:
        matched = False
        # Longest span first so "eu fui na" beats "eu fui".
        for span in range(min(config.max_repetition_span, (n - i) // 2), 1, -1):
            first = tokens[i : i + span]
            second = tokens[i + span : i + 2 * span]
            if first != second or not all(first):
                continue
            gap = words[i + span].start - words[i + span - 1].end
            if gap > config.repetition_max_gap * 2:
                continue
            group = words[i : i + span]
            found.append(
                Disfluency(
                    kind=DisfluencyKind.FALSE_START,
                    start=group[0].start,
                    end=group[-1].end,
                    text=" ".join(w.text.strip() for w in group),
                    confidence=0.8,
                    reason=f"{span}-word phrase repeated immediately",
                    meta={"span": span},
                )
            )
            i += 2 * span
            matched = True
            break
        if not matched:
            i += 1
    return found


def _dedupe_overlaps(items: list[Disfluency]) -> list[Disfluency]:
    """Keep the highest-confidence detection among overlapping spans."""
    if not items:
        return []
    ordered = sorted(items, key=lambda d: (d.start, -d.confidence))
    kept: list[Disfluency] = [ordered[0]]
    for d in ordered[1:]:
        prev = kept[-1]
        if d.start < prev.end:  # overlap
            if d.confidence > prev.confidence:
                kept[-1] = d
            continue
        kept.append(d)
    return kept
