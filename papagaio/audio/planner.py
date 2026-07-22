"""Turns detections into a renderable :class:`~papagaio.types.EditPlan`.

This is where "what is wrong" becomes "what to do about it", and where the
safety rails live:

* padding — leave a few ms of the original around each cut so consonant onsets
  and breaths survive;
* snapping — move every cut boundary to the quietest nearby instant;
* merging — collapse cuts separated by less than a crossfade's width, since two
  splices 10 ms apart sound worse than one longer cut;
* clamping — never stretch beyond what WSOLA handles cleanly.
"""

from __future__ import annotations

import numpy as np

from ..config import DetectionConfig, EditingConfig
from ..nlp.detector import DisfluencyReport
from ..types import CUT_KINDS, Disfluency, DisfluencyKind, EditKind, EditOp, EditPlan
from ..utils.logger import get_logger
from .vad import EnergyProfile, compute_energy_profile, nearest_quiet_point

log = get_logger(__name__)

__all__ = ["build_edit_plan"]


def build_edit_plan(
    report: DisfluencyReport,
    detection: DetectionConfig,
    editing: EditingConfig,
    samples: np.ndarray | None = None,
    sample_rate: int | None = None,
    min_confidence: float = 0.5,
) -> EditPlan:
    """Compile a detection report into an ordered, non-overlapping edit plan.

    Args:
        report: Output of :class:`~papagaio.nlp.DisfluencyDetector`.
        detection: Supplies the breath padding around cuts.
        editing: Supplies crossfade width and stretch clamps.
        samples: Source audio. When given, cut boundaries are snapped to nearby
            silence — worth roughly a 10× reduction in audible splice artifacts.
        sample_rate: Required when `samples` is provided.
        min_confidence: Detections below this are reported but not acted on.

    Returns:
        A normalized :class:`EditPlan` — sorted, non-overlapping, cuts merged.
    """
    profile: EnergyProfile | None = None
    if samples is not None and sample_rate:
        profile = compute_energy_profile(samples, sample_rate)
        log.debug(
            "energy profile: floor=%.5f threshold=%.5f",
            profile.noise_floor,
            profile.threshold,
        )

    ops: list[EditOp] = []
    skipped = 0

    for d in report.items:
        if d.confidence < min_confidence:
            skipped += 1
            continue
        if d.kind in CUT_KINDS:
            op = _cut_for(d, detection, editing, profile, report.source_duration)
            if op is not None:
                ops.append(op)
        elif d.kind is DisfluencyKind.FAST_SPEECH:
            ops.append(_stretch_for(d, detection, editing))
        # LOW_CONFIDENCE is advisory: reported, never rendered.

    plan = EditPlan(ops=ops, source_duration=report.source_duration).normalize()
    plan = _merge_adjacent_cuts(plan, editing)

    if skipped:
        log.info("skipped %d low-confidence detections (<%.2f)", skipped, min_confidence)
    log.info(
        "edit plan: %d ops, %.2fs removed, %.2fs → %.2fs",
        len(plan.ops),
        plan.total_cut,
        plan.source_duration,
        plan.estimated_duration(),
    )
    return plan


def _cut_for(
    d: Disfluency,
    detection: DetectionConfig,
    editing: EditingConfig,
    profile: EnergyProfile | None,
    duration: float,
) -> EditOp | None:
    """Build a padded, silence-snapped CUT for one detection."""
    pad = detection.keep_breath_padding
    # Silences are already sized to leave `target_silence` behind, so padding
    # them again would defeat the trim.
    if d.kind is DisfluencyKind.LONG_SILENCE:
        start, end = d.start, d.end
    else:
        start, end = d.start + pad, d.end - pad

    if profile is not None:
        search = max(0.02, pad)
        # Biased outward so snapping can only widen the cut into nearby quiet.
        # A symmetric search can shrink a short cut to nothing and leave the
        # disfluency audible — the one failure this whole stage exists to avoid.
        start = nearest_quiet_point(profile, start, search, bias="earlier")
        end = nearest_quiet_point(profile, end, search, bias="later")

    start = max(0.0, start)
    end = min(duration, end) if duration else end

    # Padding/snapping can invert a very short detection; drop it rather than
    # emit a zero- or negative-length cut.
    if end - start < 0.01:
        log.debug("dropping too-short cut for %r (%.3fs)", d.text, end - start)
        return None

    return EditOp(
        kind=EditKind.CUT,
        start=start,
        end=end,
        source=d.kind,
        reason=f"{d.kind.value}: {d.text or d.reason}".strip(),
    )


def _stretch_for(d: Disfluency, detection: DetectionConfig, editing: EditingConfig) -> EditOp:
    """Build a clamped STRETCH that brings a fast burst down to target rate."""
    rate = float(d.meta.get("rate", detection.max_syllables_per_second))
    target = float(d.meta.get("target_rate", detection.target_syllables_per_second))
    factor = rate / target if target > 0 else 1.0
    factor = float(np.clip(factor, editing.min_stretch_factor, editing.max_stretch_factor))

    return EditOp(
        kind=EditKind.STRETCH,
        start=d.start,
        end=d.end,
        factor=factor,
        source=d.kind,
        reason=f"slow {rate:.1f}→{target:.1f} syl/s (×{factor:.2f})",
    )


def _merge_adjacent_cuts(plan: EditPlan, editing: EditingConfig) -> EditPlan:
    """Collapse cuts separated by less material than a crossfade needs.

    Two splices closer together than the crossfade width would fade into each
    other and produce a stutter of their own; removing the sliver between them
    is both cleaner and shorter.
    """
    fade = editing.crossfade_ms / 1000.0
    merged: list[EditOp] = []
    for op in plan.ops:
        if (
            op.kind is EditKind.CUT
            and merged
            and merged[-1].kind is EditKind.CUT
            and op.start - merged[-1].end < fade * 2
        ):
            merged[-1].end = op.end
            merged[-1].reason = f"{merged[-1].reason} + {op.reason}"
            continue
        merged.append(op)
    plan.ops = merged
    return plan
