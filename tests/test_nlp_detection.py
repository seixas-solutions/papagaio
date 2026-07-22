"""Detection tests. The high-value cases are the *negatives*: Papagaio deleting
a real word is far worse than missing a filler."""

from __future__ import annotations

from itertools import pairwise

import pytest
from conftest import make_transcript, make_words

from papagaio.config import DetectionConfig
from papagaio.nlp.detector import DisfluencyDetector
from papagaio.nlp.fillers import build_lexicon, detect_fillers
from papagaio.nlp.lexicons import get_lexicon
from papagaio.nlp.pacing import count_syllables, detect_long_silences, speaking_rate
from papagaio.nlp.repetitions import detect_repetitions
from papagaio.types import DisfluencyKind

# --- Lexicon safety -----------------------------------------------------------


def test_pt_copula_is_not_a_hesitation_tier_filler():
    """'é' must never be auto-cut: it is the copula as often as a hesitation."""
    lex = get_lexicon("pt")
    assert lex.classify("é") == "discourse"
    assert "é" not in lex.hesitation


def test_english_um_does_not_become_a_hard_filler_when_languages_merge():
    """Merging pt+en must not let English 'um' delete Portuguese 'um' (a/one)."""
    merged = get_lexicon(["pt", "en"])
    assert merged.classify("um") is None  # pt protects it
    assert get_lexicon("en").classify("um") == "discourse"


def test_protected_words_override_user_supplied_fillers():
    cfg = DetectionConfig(extra_fillers=["então"], protected_words=["então"])
    lex = build_lexicon(cfg, "pt")
    assert lex.classify("então") is None


def test_unknown_language_falls_back_to_union():
    lex = get_lexicon("gl")
    assert lex.classify("hmm") == "hesitation"


# --- Fillers ------------------------------------------------------------------


def test_detects_non_lexical_hesitation():
    words = make_words([("Eu", 0.0, 0.3), ("hmm", 0.4, 0.9), ("acho", 1.0, 1.4)])
    found = detect_fillers(words, DetectionConfig())
    assert [d.text for d in found] == ["hmm"]
    assert found[0].confidence > 0.9


def test_does_not_cut_meaningful_tipo():
    """'um tipo de café' — 'tipo' is a noun here, spoken with no pause or drawl."""
    words = make_words(
        [("um", 0.0, 0.15), ("tipo", 0.16, 0.35), ("de", 0.36, 0.45), ("café", 0.46, 0.8)]
    )
    assert detect_fillers(words, DetectionConfig()) == []


def test_cuts_pause_flanked_tipo():
    """'e aí ... tipo ... sabe' — parenthetical delivery makes it a tic."""
    words = make_words(
        [("e", 0.0, 0.15), ("aí", 0.2, 0.5), ("tipo", 0.9, 1.15), ("sabe", 1.6, 1.9)]
    )
    found = detect_fillers(words, DetectionConfig())
    assert "tipo" in [d.text for d in found]


def test_drawled_e_is_caught_but_short_copula_is_not():
    drawled = make_words([("Ele", 0.0, 0.3), ("é", 0.35, 0.75), ("bom", 0.8, 1.1)])
    short = make_words([("Ele", 0.0, 0.3), ("é", 0.32, 0.42), ("bom", 0.45, 0.75)])
    assert [d.text for d in detect_fillers(drawled, DetectionConfig())] == ["é"]
    assert detect_fillers(short, DetectionConfig()) == []


def test_multiword_phrase_matched_greedily():
    words = make_words(
        [("Foi", 0.0, 0.3), ("tipo", 0.6, 0.8), ("assim", 0.81, 1.1), ("difícil", 1.5, 2.0)]
    )
    found = detect_fillers(words, DetectionConfig())
    assert len(found) == 1
    assert found[0].text == "tipo assim"
    assert found[0].meta["n_words"] == 2


def test_absurdly_long_filler_span_is_ignored():
    """A multi-second 'hmm' is a misalignment, not a hesitation."""
    words = make_words([("hmm", 0.0, 5.0), ("sim", 5.1, 5.4)])
    assert detect_fillers(words, DetectionConfig(max_filler_duration=1.5)) == []


def test_fillers_disabled_by_config():
    words = make_words([("hmm", 0.0, 0.4)])
    assert detect_fillers(words, DetectionConfig(remove_fillers=False)) == []


# --- Repetitions --------------------------------------------------------------


def test_immediate_word_repetition_keeps_the_last():
    words = make_words([("o", 0.0, 0.1), ("gato", 0.2, 0.5), ("gato", 0.6, 0.9)])
    found = detect_repetitions(words, DetectionConfig())
    rep = [d for d in found if d.kind is DisfluencyKind.REPETITION]
    assert len(rep) == 1
    # The *first* occurrence is cut; the completed one survives.
    assert rep[0].start == pytest.approx(0.2)
    assert rep[0].end == pytest.approx(0.5)


def test_emphasis_repetition_is_preserved():
    words = make_words([("muito", 0.0, 0.4), ("muito", 0.45, 0.85), ("bom", 0.9, 1.2)])
    assert [d for d in detect_repetitions(words, DetectionConfig())
            if d.kind is DisfluencyKind.REPETITION] == []


def test_repetition_across_a_long_gap_is_not_a_stutter():
    words = make_words([("casa", 0.0, 0.4), ("casa", 2.0, 2.4)])
    assert detect_repetitions(words, DetectionConfig()) == []


def test_stutter_fragment_detected():
    words = make_words([("co-", 0.0, 0.15), ("comida", 0.2, 0.7)])
    found = detect_repetitions(words, DetectionConfig())
    stutters = [d for d in found if d.kind is DisfluencyKind.STUTTER]
    assert len(stutters) == 1
    assert stutters[0].confidence > 0.9  # explicit hyphen from the ASR


def test_prefix_word_that_is_a_real_word_needs_the_gap_to_be_tight():
    """'a apple' shares a prefix but is legitimate; a wide gap rules it out."""
    words = make_words([("com", 0.0, 0.3), ("comida", 1.5, 2.0)])
    assert detect_repetitions(words, DetectionConfig()) == []


def test_phrase_level_false_start():
    words = make_words(
        [("eu", 0.0, 0.1), ("fui", 0.15, 0.4),
         ("eu", 0.5, 0.6), ("fui", 0.65, 0.9), ("na", 0.95, 1.05), ("loja", 1.1, 1.5)]
    )
    found = detect_repetitions(words, DetectionConfig())
    assert any(d.kind is DisfluencyKind.FALSE_START for d in found)


# --- Pacing -------------------------------------------------------------------


def test_long_silence_trimmed_to_target_not_removed():
    cfg = DetectionConfig(max_silence=0.9, target_silence=0.35)
    words = make_words([("um", 0.0, 0.3), ("dois", 2.3, 2.6)])
    found = detect_long_silences(words, cfg)
    assert len(found) == 1
    gap = 2.0
    assert found[0].duration == pytest.approx(gap - cfg.target_silence, abs=1e-6)


def test_short_pause_untouched():
    words = make_words([("um", 0.0, 0.3), ("dois", 0.7, 1.0)])
    assert detect_long_silences(words, DetectionConfig()) == []


def test_syllable_counting():
    assert count_syllables("casa") == 2
    assert count_syllables("comida") == 3
    assert count_syllables("a") == 1
    assert count_syllables("") == 0


def test_speaking_rate_excludes_silence():
    """Two identical words with different pauses must have the same rate."""
    tight = make_words([("casa", 0.0, 0.4), ("casa", 0.4, 0.8)])
    loose = make_words([("casa", 0.0, 0.4), ("casa", 3.0, 3.4)])
    assert speaking_rate(tight) == pytest.approx(speaking_rate(loose))


# --- Orchestration ------------------------------------------------------------


def test_detector_end_to_end_and_conflict_resolution():
    words = make_words(
        [("Então", 0.0, 0.4), ("hmm", 0.5, 0.9), ("eu", 1.0, 1.1),
         ("eu", 1.15, 1.3), ("fui", 1.35, 1.7), ("lá", 4.0, 4.3)]
    )
    report = DisfluencyDetector(DetectionConfig()).detect(make_transcript(words, duration=5.0))

    kinds = {d.kind for d in report.items}
    assert DisfluencyKind.FILLER in kinds
    assert DisfluencyKind.REPETITION in kinds
    assert DisfluencyKind.LONG_SILENCE in kinds

    # No two editable detections may overlap — the renderer assumes it.
    editable = sorted(
        (d for d in report.items if d.kind is not DisfluencyKind.LOW_CONFIDENCE),
        key=lambda d: d.start,
    )
    for a, b in pairwise(editable):
        assert a.end <= b.start + 1e-9


def test_low_confidence_is_advisory_only():
    """A mumbled word is flagged for review, never counted as removable."""
    words = make_words([("mumble", 0.0, 0.4)], probability=0.2)
    report = DisfluencyDetector(DetectionConfig()).detect(make_transcript(words, duration=0.4))
    lc = report.by_kind(DisfluencyKind.LOW_CONFIDENCE)
    assert len(lc) == 1
    assert lc[0].meta["advisory"] is True
    assert report.removable_duration == pytest.approx(0.0)


def test_empty_transcript_is_safe():
    report = DisfluencyDetector(DetectionConfig()).detect(make_transcript([]))
    assert report.items == []
