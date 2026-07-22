"""DSP tests: splice quality, time-stretch fidelity, plan rendering."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import SAMPLE_RATE

from papagaio.audio.editor import crossfade_concat, render_plan, snap_to_zero_crossing
from papagaio.audio.timestretch import time_stretch, wsola
from papagaio.audio.vad import compute_energy_profile, find_silences, nearest_quiet_point
from papagaio.config import EditingConfig
from papagaio.types import EditKind, EditOp, EditPlan
from papagaio.utils.audio_io import AudioBuffer


def _max_step(x: np.ndarray) -> float:
    """Largest sample-to-sample jump — the signature of a splice click."""
    return float(np.max(np.abs(np.diff(x)))) if x.size > 1 else 0.0


# --- Time stretching ----------------------------------------------------------


@pytest.mark.parametrize("factor", [0.75, 1.25, 1.5])
def test_wsola_hits_target_length(tone, factor):
    out = wsola(tone.samples, tone.sample_rate, factor)
    expected = len(tone.samples) * factor
    # WSOLA quantizes to whole frames; a few percent of drift is inherent.
    assert out.shape[0] == pytest.approx(expected, rel=0.06)


def test_wsola_preserves_pitch(tone):
    """A 220 Hz tone slowed 1.5× must still be 220 Hz — that is the whole point."""
    out = wsola(tone.samples, tone.sample_rate, 1.5)

    def dominant_hz(x: np.ndarray) -> float:
        spectrum = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        return float(np.fft.rfftfreq(len(x), 1 / SAMPLE_RATE)[np.argmax(spectrum)])

    assert dominant_hz(out) == pytest.approx(dominant_hz(tone.samples), abs=3.0)


def test_wsola_does_not_blow_up_amplitude(tone):
    """Envelope normalization must hold the level flat across the whole output."""
    out = wsola(tone.samples, tone.sample_rate, 1.4)
    assert np.max(np.abs(out)) < np.max(np.abs(tone.samples)) * 1.15
    # Sample the interior RMS; the ramps at each end are expected to be quieter.
    interior = out[len(out) // 4 : 3 * len(out) // 4]
    assert np.sqrt(np.mean(interior**2)) == pytest.approx(
        np.sqrt(np.mean(tone.samples**2)), rel=0.2
    )


def test_unity_factor_is_a_no_op(tone):
    assert np.array_equal(time_stretch(tone.samples, tone.sample_rate, 1.0), tone.samples)


def test_stereo_channels_stay_aligned():
    """Offsets are computed on the downmix, so both channels must shift together."""
    t = np.arange(0, 1.0, 1 / SAMPLE_RATE, dtype=np.float32)
    mono = (0.4 * np.sin(2 * np.pi * 200 * t)).astype(np.float32)
    stereo = np.stack([mono, mono], axis=1)
    out = time_stretch(stereo, SAMPLE_RATE, 1.3)
    assert out.ndim == 2 and out.shape[1] == 2
    assert np.allclose(out[:, 0], out[:, 1], atol=1e-6)


def test_empty_input_is_safe():
    assert wsola(np.zeros(0, dtype=np.float32), SAMPLE_RATE, 1.5).size == 0


# --- Splicing -----------------------------------------------------------------

def test_crossfade_removes_the_step_a_hard_cut_leaves():
    """Splicing +0.8 onto -0.8 is a 1.6 step — a click. The crossfade ramps it.

    Constant blocks are used deliberately: two sine segments can join at a zero
    crossing by luck, which would make this pass without testing anything.
    """
    a = np.full(4000, 0.8, dtype=np.float32)
    b = np.full(4000, -0.8, dtype=np.float32)

    hard = np.concatenate([a, b])
    faded = crossfade_concat([a, b], fade=int(SAMPLE_RATE * 0.02))

    assert _max_step(hard) == pytest.approx(1.6, abs=1e-5)
    assert _max_step(faded) < 0.02


def test_crossfade_holds_level_at_the_join():
    """Equal-power, not linear: the midpoint must not dip."""
    a = np.full(4000, 0.5, dtype=np.float32)
    b = np.full(4000, 0.5, dtype=np.float32)
    out = crossfade_concat([a, b], fade=800)
    # Constant, correlated signals through a sin/cos pair peak at ~sqrt(2)·0.5.
    assert np.min(np.abs(out)) >= 0.49
    assert np.max(np.abs(out)) <= 0.72


def test_crossfade_length_accounts_for_the_overlap():
    a = np.ones(1000, dtype=np.float32)
    b = np.ones(1000, dtype=np.float32)
    assert crossfade_concat([a, b], fade=200).shape[0] == 1800


def test_crossfade_clamps_for_short_pieces():
    a = np.ones(10, dtype=np.float32)
    b = np.ones(10, dtype=np.float32)
    out = crossfade_concat([a, b], fade=5000)
    assert out.shape[0] > 0 and np.all(np.isfinite(out))


def test_zero_crossing_snapping():
    t = np.arange(0, 0.1, 1 / SAMPLE_RATE, dtype=np.float32)
    sine = np.sin(2 * np.pi * 100 * t).astype(np.float32)
    idx = 100
    snapped = snap_to_zero_crossing(sine, idx, search=200)
    assert abs(sine[snapped]) < abs(sine[idx])
    assert abs(snapped - idx) <= 200


def test_zero_crossing_returns_input_when_none_found():
    dc = np.full(1000, 0.5, dtype=np.float32)
    assert snap_to_zero_crossing(dc, 500, search=50) == 500


# --- VAD ----------------------------------------------------------------------


def test_find_silences_locates_the_gaps(speech_like):
    silences = find_silences(speech_like.samples, speech_like.sample_rate, min_duration=0.15)
    assert len(silences) >= 2
    # First gap sits just after the first 0.4 s burst.
    assert silences[0][0] == pytest.approx(0.4, abs=0.06)


def test_nearest_quiet_point_moves_into_silence(speech_like):
    profile = compute_energy_profile(speech_like.samples, speech_like.sample_rate)
    # 0.38 s is inside the first burst; the gap starts at 0.4 s.
    quiet = nearest_quiet_point(profile, 0.38, search=0.1)
    assert quiet > 0.39
    assert profile.is_silent(quiet)


def test_energy_profile_handles_empty_input():
    profile = compute_energy_profile(np.zeros(0, dtype=np.float32), SAMPLE_RATE)
    assert profile.rms.size == 0
    assert nearest_quiet_point(profile, 1.0) == 1.0


# --- Rendering ----------------------------------------------------------------


def test_render_cut_shortens_audio(tone):
    plan = EditPlan(
        ops=[EditOp(kind=EditKind.CUT, start=0.5, end=1.0)],
        source_duration=tone.duration,
    )
    out = render_plan(tone, plan, EditingConfig())
    assert out.duration == pytest.approx(1.5, abs=0.05)


def test_render_stretch_lengthens_audio(tone):
    plan = EditPlan(
        ops=[EditOp(kind=EditKind.STRETCH, start=0.5, end=1.5, factor=1.5)],
        source_duration=tone.duration,
    )
    out = render_plan(tone, plan, EditingConfig())
    assert out.duration == pytest.approx(2.5, abs=0.15)


def test_render_empty_plan_returns_input_unchanged(tone):
    out = render_plan(tone, EditPlan(ops=[], source_duration=tone.duration), EditingConfig())
    assert np.array_equal(out.samples, tone.samples)


def test_render_multiple_cuts(tone):
    plan = EditPlan(
        ops=[
            EditOp(kind=EditKind.CUT, start=0.2, end=0.4),
            EditOp(kind=EditKind.CUT, start=1.0, end=1.3),
        ],
        source_duration=tone.duration,
    ).normalize()
    out = render_plan(tone, plan, EditingConfig())
    assert out.duration == pytest.approx(2.0 - 0.5, abs=0.08)
    assert np.all(np.isfinite(out.samples))


def test_render_preserves_stereo_layout():
    t = np.arange(0, 2.0, 1 / SAMPLE_RATE, dtype=np.float32)
    stereo = np.stack(
        [0.3 * np.sin(2 * np.pi * 200 * t), 0.3 * np.sin(2 * np.pi * 300 * t)], axis=1
    )
    buf = AudioBuffer(samples=stereo.astype(np.float32), sample_rate=SAMPLE_RATE)
    plan = EditPlan(ops=[EditOp(kind=EditKind.CUT, start=0.5, end=1.0)], source_duration=2.0)
    out = render_plan(buf, plan, EditingConfig())
    assert out.samples.ndim == 2 and out.channels == 2


def test_render_cut_of_everything_is_survivable(tone):
    plan = EditPlan(
        ops=[EditOp(kind=EditKind.CUT, start=0.0, end=2.0)],
        source_duration=tone.duration,
    )
    out = render_plan(tone, plan, EditingConfig())
    assert out.n_frames == 0
