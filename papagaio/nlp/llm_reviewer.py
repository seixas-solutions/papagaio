"""Optional second opinion from a local LLM via `mlx-lm`.

The rule-based detectors are fast and predictable but context-blind: they cannot
tell "tipo assim, sei lá" (tic) from "esse tipo assim é raro" (meaningful). This
module hands the *ambiguous* detections — discourse-tier fillers and false
starts — to a small instruct model running locally on Metal, and asks it to keep
or drop each one.

Entirely optional and off by default. Everything runs locally; no audio or text
leaves the machine.
"""

from __future__ import annotations

import json
import re

from ..types import Disfluency, DisfluencyKind, Transcript
from ..utils.device import has_module
from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["LLMReviewer", "DEFAULT_REVIEW_MODEL"]

DEFAULT_REVIEW_MODEL = "mlx-community/Qwen2.5-7B-Instruct-4bit"

# Kinds where context genuinely changes the answer. Non-lexical hesitations and
# silences are unambiguous, so sending them to an LLM would only add latency
# and a chance of a wrong veto.
_REVIEWABLE = {DisfluencyKind.FILLER, DisfluencyKind.FALSE_START, DisfluencyKind.REPETITION}

_PROMPT = """You are a speech-editing assistant. Below is a transcript excerpt \
in {language}. A rule-based detector flagged the segment marked with «...» as a \
possible disfluency (a filler word, verbal tic, or accidental repetition) that \
should be deleted from the audio.

Excerpt: {context}
Flagged text: "{text}"
Detector's reason: {reason}

Decide whether deleting the flagged text would leave the sentence natural and \
meaning-preserving. Answer with JSON only, no other text:
{{"remove": true or false, "confidence": 0.0-1.0, "why": "<8 words max>"}}"""


class LLMReviewer:
    """Confirms or vetoes ambiguous detections using a local MLX model."""

    def __init__(
        self,
        model: str = DEFAULT_REVIEW_MODEL,
        context_words: int = 12,
        min_confidence_to_keep: float = 0.5,
        max_tokens: int = 96,
    ) -> None:
        self.model_id = model
        self.context_words = context_words
        self.min_confidence_to_keep = min_confidence_to_keep
        self.max_tokens = max_tokens
        self._loaded: tuple = ()

    @staticmethod
    def is_available() -> bool:
        return has_module("mlx") and has_module("mlx_lm")

    def _load(self):
        if not self._loaded:
            if not self.is_available():
                raise RuntimeError(
                    "LLM review needs mlx-lm. Install with:  pip install 'papagaio[mlx]'"
                )
            from mlx_lm import load

            log.info("loading review model %s (first run downloads weights)", self.model_id)
            self._loaded = load(self.model_id)
        return self._loaded

    def review(
        self,
        items: list[Disfluency],
        transcript: Transcript,
    ) -> list[Disfluency]:
        """Return `items` with ambiguous entries confirmed, rescored, or dropped.

        Unreviewable kinds pass through untouched. If the model fails or emits
        unparseable output for an item, that item is kept as-is — the LLM can
        only veto with an explicit, parseable "no".
        """
        reviewable = [d for d in items if d.kind in _REVIEWABLE and d.confidence < 0.95]
        if not reviewable:
            return items

        from mlx_lm import generate

        model, tokenizer = self._load()
        words = transcript.words
        vetoed: set[int] = set()

        log.info("LLM review: %d ambiguous detections", len(reviewable))
        for d in reviewable:
            prompt = _PROMPT.format(
                language=transcript.language,
                context=_context_for(words, d, self.context_words),
                text=d.text,
                reason=d.reason,
            )
            messages = [{"role": "user", "content": prompt}]
            try:
                chat = tokenizer.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                raw = generate(
                    model, tokenizer, prompt=chat, max_tokens=self.max_tokens, verbose=False
                )
                verdict = _parse_verdict(raw)
            except Exception as exc:
                log.debug("LLM review failed for %r: %s", d.text, exc)
                continue

            if verdict is None:
                continue
            if not verdict["remove"] or verdict["confidence"] < self.min_confidence_to_keep:
                vetoed.add(id(d))
                log.debug("LLM vetoed %r: %s", d.text, verdict.get("why", ""))
            else:
                # Blend rule confidence with the model's, keeping the rules' floor.
                d.confidence = max(d.confidence, (d.confidence + verdict["confidence"]) / 2)
                d.reason = f"{d.reason} [llm: {verdict.get('why', 'confirmed')}]"

        kept = [d for d in items if id(d) not in vetoed]
        log.info("LLM review vetoed %d of %d", len(items) - len(kept), len(reviewable))
        return kept


def _context_for(words: list, d: Disfluency, window: int) -> str:
    """Render surrounding words with the flagged span marked by «guillemets»."""
    inside = [i for i, w in enumerate(words) if w.start >= d.start - 1e-6 and w.end <= d.end + 1e-6]
    if not inside:
        return d.text
    lo, hi = inside[0], inside[-1]
    before = " ".join(w.text.strip() for w in words[max(0, lo - window) : lo])
    flagged = " ".join(w.text.strip() for w in words[lo : hi + 1])
    after = " ".join(w.text.strip() for w in words[hi + 1 : hi + 1 + window])
    return f"{before} «{flagged}» {after}".strip()


def _parse_verdict(raw: str) -> dict | None:
    """Extract the JSON object from a model response, tolerating stray prose."""
    match = re.search(r"\{[^{}]*\}", raw, re.DOTALL)
    if not match:
        return None
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return None
    if "remove" not in data:
        return None
    return {
        "remove": bool(data["remove"]),
        "confidence": float(data.get("confidence", 0.5)),
        "why": str(data.get("why", ""))[:60],
    }
