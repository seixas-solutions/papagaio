"""Planner and timeline tests — the layer where detections become edits."""

from __future__ import annotations

import pytest
from conftest import make_transcript, make_words

from papagaio.audio.planner import build_edit_plan
from papagaio.config import DetectionConfig, EditingConfig
from papagaio.nlp.detector import DisfluencyReport
from papagaio.types import (
    Disfluency,
    DisfluencyKind,
    EditKind,
    EditOp,
    EditPlan,
)
from papagaio.utils.timeline import TimelineMap, remap_transcript


def _report(items, duration=10.0) -> DisfluencyReport:
    return DisfluencyReport(items=items, language="pt", source_duration=duration)


# --- EditPlan invariants ------------------------------------------------------


def test_normalize_merges_overlapping_cuts():
    plan = EditPlan(
        ops=[
            EditOp(EditKind.CUT, 1.0, 2.0),
            EditOp(EditKind.CUT, 1.5, 3.0),
        ],
        source_duration=10.0,
    ).normalize()
    assert len(plan.ops) == 1
    assert (plan.ops[0].start, plan.ops[0].end) == (1.0, 3.0)


def test_normalize_drops_stretches_colliding_with_cuts():
    plan = EditPlan(
        ops=[
            EditOp(EditKind.CUT, 1.0, 2.0),
            EditOp(EditKind.STRETCH, 1.5, 2.5, factor=1.4),
        ],
        source_duration=10.0,
    ).normalize()
    assert [o.kind for o in plan.ops] == [EditKind.CUT]


def test_estimated_duration_accounts_for_both_op_kinds():
    plan = EditPlan(
        ops=[
            EditOp(EditKind.CUT, 1.0, 2.0),               # -1.0 s
            EditOp(EditKind.STRETCH, 4.0, 6.0, factor=1.5),  # +1.0 s
        ],
        source_duration=10.0,
    ).normalize()
    assert plan.estimated_duration() == pytest.approx(10.0)


# --- Planner ------------------------------------------------------------------


def test_padding_keeps_breath_around_a_cut():
    cfg = DetectionConfig(keep_breath_padding=0.05)
    d = Disfluency(DisfluencyKind.FILLER, start=1.0, end=1.5, text="hmm", confidence=0.98)
    plan = build_edit_plan(_report([d]), cfg, EditingConfig())
    assert len(plan.ops) == 1
    assert plan.ops[0].start == pytest.approx(1.05)
    assert plan.ops[0].end == pytest.approx(1.45)


def test_silences_are_not_padded_again():
    """LONG_SILENCE spans are pre-sized; padding them would undo the trim."""
    cfg = DetectionConfig(keep_breath_padding=0.05)
    d = Disfluency(DisfluencyKind.LONG_SILENCE, start=1.0, end=2.0, confidence=0.95)
    plan = build_edit_plan(_report([d]), cfg, EditingConfig())
    assert (plan.ops[0].start, plan.ops[0].end) == pytest.approx((1.0, 2.0))


def test_padding_that_inverts_a_short_detection_drops_it():
    cfg = DetectionConfig(keep_breath_padding=0.1)
    d = Disfluency(DisfluencyKind.FILLER, start=1.0, end=1.05, text="é", confidence=0.9)
    assert build_edit_plan(_report([d]), cfg, EditingConfig()).ops == []


def test_low_confidence_detections_are_not_applied():
    d = Disfluency(DisfluencyKind.FILLER, start=1.0, end=1.5, text="tipo", confidence=0.3)
    plan = build_edit_plan(_report([d]), DetectionConfig(), EditingConfig(), min_confidence=0.5)
    assert plan.ops == []


def test_advisory_kinds_never_become_edits():
    d = Disfluency(DisfluencyKind.LOW_CONFIDENCE, start=1.0, end=1.5, confidence=0.99)
    assert build_edit_plan(_report([d]), DetectionConfig(), EditingConfig()).ops == []


def test_fast_speech_becomes_a_clamped_stretch():
    d = Disfluency(
        DisfluencyKind.FAST_SPEECH,
        start=1.0,
        end=3.0,
        confidence=0.9,
        meta={"rate": 20.0, "target_rate": 5.5},  # ratio 3.6× — must be clamped
    )
    editing = EditingConfig(max_stretch_factor=1.6)
    plan = build_edit_plan(_report([d]), DetectionConfig(), editing)
    assert plan.ops[0].kind is EditKind.STRETCH
    assert plan.ops[0].factor == pytest.approx(1.6)


def test_nearby_cuts_are_merged():
    """Two splices closer than a crossfade would fade into each other."""
    items = [
        Disfluency(DisfluencyKind.FILLER, 1.0, 1.2, "é", confidence=0.9),
        Disfluency(DisfluencyKind.FILLER, 1.22, 1.4, "hmm", confidence=0.9),
    ]
    editing = EditingConfig(crossfade_ms=30.0)
    plan = build_edit_plan(
        _report(items), DetectionConfig(keep_breath_padding=0.0), editing
    )
    assert len(plan.ops) == 1
    assert plan.ops[0].end == pytest.approx(1.4)


def test_snapping_never_shrinks_a_cut(speech_like):
    """Quiet-snapping must widen a cut, never erode it.

    A symmetric search can pull the end inward until the filler survives the
    "removal" — which is the one thing this stage must not do.
    """
    d = Disfluency(DisfluencyKind.FILLER, start=0.45, end=0.62, text="tipo", confidence=0.9)
    cfg = DetectionConfig(keep_breath_padding=0.02)
    requested = (d.end - cfg.keep_breath_padding) - (d.start + cfg.keep_breath_padding)

    plan = build_edit_plan(
        _report([d], duration=speech_like.duration),
        cfg,
        EditingConfig(),
        samples=speech_like.samples,
        sample_rate=speech_like.sample_rate,
    )
    assert len(plan.ops) == 1
    assert plan.ops[0].duration >= requested - 1e-6


def test_cuts_snap_to_silence_when_audio_is_supplied(speech_like):
    """A cut proposed inside a burst should migrate to the neighbouring gap."""
    d = Disfluency(DisfluencyKind.FILLER, start=0.35, end=0.45, text="é", confidence=0.9)
    plan = build_edit_plan(
        _report([d], duration=speech_like.duration),
        DetectionConfig(keep_breath_padding=0.02),
        EditingConfig(),
        samples=speech_like.samples,
        sample_rate=speech_like.sample_rate,
    )
    assert len(plan.ops) == 1
    # The burst ends at 0.4 s; the snapped cut must sit at or past that.
    assert plan.ops[0].start >= 0.37


# --- Timeline -----------------------------------------------------------------


def test_timeline_shifts_time_after_a_cut():
    plan = EditPlan(ops=[EditOp(EditKind.CUT, 1.0, 2.0)], source_duration=10.0)
    tmap = TimelineMap(plan)
    assert tmap.to_output(0.5) == pytest.approx(0.5)   # before the cut
    assert tmap.to_output(3.0) == pytest.approx(2.0)   # after: shifted back 1 s
    assert tmap.to_output(1.5) is None                 # inside the cut
    assert tmap.output_duration == pytest.approx(9.0)


def test_timeline_scales_time_inside_a_stretch():
    plan = EditPlan(
        ops=[EditOp(EditKind.STRETCH, 2.0, 4.0, factor=2.0)], source_duration=10.0
    )
    tmap = TimelineMap(plan)
    assert tmap.to_output(2.0) == pytest.approx(2.0)
    assert tmap.to_output(3.0) == pytest.approx(4.0)   # midpoint, doubled
    assert tmap.to_output(4.0) == pytest.approx(6.0)
    assert tmap.output_duration == pytest.approx(12.0)


def test_remap_transcript_drops_cut_words_and_reflows_the_rest():
    words = make_words(
        [("um", 0.0, 0.5), ("hmm", 1.0, 1.5), ("dois", 2.0, 2.5), ("três", 3.0, 3.5)]
    )
    transcript = make_transcript(words, duration=4.0)
    plan = EditPlan(ops=[EditOp(EditKind.CUT, 1.0, 1.5)], source_duration=4.0)

    edited = remap_transcript(transcript, plan)
    texts = [w.text for w in edited.words]
    assert "hmm" not in texts
    assert texts == ["um", "dois", "três"]
    # "dois" started at 2.0; with 0.5 s removed it now starts at 1.5.
    assert edited.words[1].start == pytest.approx(1.5)
    # Timestamps stay strictly increasing after the reflow.
    assert all(a.end <= b.start for a, b in zip(edited.words, edited.words[1:], strict=False))


def test_remap_with_empty_plan_is_identity():
    words = make_words([("um", 0.0, 0.5), ("dois", 1.0, 1.5)])
    transcript = make_transcript(words, duration=2.0)
    edited = remap_transcript(transcript, EditPlan(ops=[], source_duration=2.0))
    assert [(w.text, w.start) for w in edited.words] == [("um", 0.0), ("dois", 1.0)]
