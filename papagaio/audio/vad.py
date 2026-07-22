"""Lightweight energy-based voice activity detection.

Not a replacement for a neural VAD — its job is narrower: given a cut point the
NLP layer proposed, find the quietest nearby instant to actually splice at. A
splice through silence is inaudible; a splice through a vowel is a click no
crossfade fully hides.

The noise floor is estimated from a low percentile of the frame energies, so it
adapts to room tone rather than assuming digital silence.
"""

from __future__ import annotations

import numpy as np

from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["EnergyProfile", "compute_energy_profile", "find_silences", "nearest_quiet_point"]

_FRAME_MS = 10.0


class EnergyProfile:
    """Frame-wise RMS envelope with an adaptive noise floor."""

    def __init__(self, rms: np.ndarray, sample_rate: int, frame_ms: float) -> None:
        self.rms = rms
        self.sample_rate = sample_rate
        self.frame_ms = frame_ms
        self.hop = int(sample_rate * frame_ms / 1000.0)
        # 10th percentile ≈ room tone; anything near it counts as silence.
        self.noise_floor = float(np.percentile(rms, 10)) if rms.size else 0.0
        self.speech_level = float(np.percentile(rms, 90)) if rms.size else 0.0

    @property
    def threshold(self) -> float:
        """Silence/speech boundary, placed logarithmically between the two levels."""
        floor = max(self.noise_floor, 1e-6)
        peak = max(self.speech_level, floor * 2)
        return float(np.sqrt(floor * peak))  # geometric mean = midpoint in dB

    def time_to_frame(self, t: float) -> int:
        return int(t * self.sample_rate / self.hop)

    def frame_to_time(self, i: int) -> float:
        return i * self.hop / self.sample_rate

    def is_silent(self, t: float) -> bool:
        idx = self.time_to_frame(t)
        if not 0 <= idx < len(self.rms):
            return True
        return bool(self.rms[idx] < self.threshold)


def compute_energy_profile(
    samples: np.ndarray,
    sample_rate: int,
    frame_ms: float = _FRAME_MS,
) -> EnergyProfile:
    """RMS envelope on a `frame_ms` grid (non-overlapping frames)."""
    if samples.ndim > 1:
        samples = samples.mean(axis=1)
    hop = max(1, int(sample_rate * frame_ms / 1000.0))
    n_frames = len(samples) // hop
    if n_frames == 0:
        return EnergyProfile(np.zeros(0, dtype=np.float64), sample_rate, frame_ms)
    frames = samples[: n_frames * hop].reshape(n_frames, hop).astype(np.float64)
    rms = np.sqrt(np.mean(frames**2, axis=1))
    return EnergyProfile(rms, sample_rate, frame_ms)


def find_silences(
    samples: np.ndarray,
    sample_rate: int,
    min_duration: float = 0.2,
    frame_ms: float = _FRAME_MS,
) -> list[tuple[float, float]]:
    """Silent intervals of at least `min_duration` seconds, as ``(start, end)``."""
    profile = compute_energy_profile(samples, sample_rate, frame_ms)
    if profile.rms.size == 0:
        return []

    quiet = profile.rms < profile.threshold
    silences: list[tuple[float, float]] = []
    run_start: int | None = None

    for i, is_quiet in enumerate(quiet):
        if is_quiet and run_start is None:
            run_start = i
        elif not is_quiet and run_start is not None:
            start_t = profile.frame_to_time(run_start)
            end_t = profile.frame_to_time(i)
            if end_t - start_t >= min_duration:
                silences.append((start_t, end_t))
            run_start = None

    if run_start is not None:
        start_t = profile.frame_to_time(run_start)
        end_t = profile.frame_to_time(len(quiet))
        if end_t - start_t >= min_duration:
            silences.append((start_t, end_t))

    return silences


def nearest_quiet_point(
    profile: EnergyProfile,
    t: float,
    search: float = 0.08,
    bias: str = "any",
) -> float:
    """Lowest-energy instant near `t`.

    Args:
        profile: Energy envelope of the source.
        t: Time to snap, in seconds.
        search: Half-width of the search, in seconds.
        bias: Which direction the search may travel.
            ``"any"`` searches ±`search` symmetrically.
            ``"earlier"`` searches mostly backwards, ``"later"`` mostly forwards.

    The bias exists for cut boundaries. A symmetric search can pull a cut's end
    *inward*, shrinking the removal until the filler is still audible — which is
    exactly what a cut must never do. Biasing the start earlier and the end later
    means snapping can only grow a cut into surrounding quiet, never erode it.

    Returns `t` unchanged when the profile is empty or the window is degenerate,
    so callers can apply this unconditionally.
    """
    if profile.rms.size == 0:
        return t
    span = max(1, profile.time_to_frame(search))
    # A small allowance in the "wrong" direction: a boundary sitting a frame or
    # two inside silence should still be free to tighten.
    slack = max(1, span // 4)

    centre = profile.time_to_frame(t)
    if bias == "earlier":
        lo, hi = centre - span, centre + slack
    elif bias == "later":
        lo, hi = centre - slack, centre + span
    else:
        lo, hi = centre - span, centre + span

    lo = max(0, lo)
    hi = min(len(profile.rms), hi + 1)
    if hi <= lo:
        return t
    best = lo + int(np.argmin(profile.rms[lo:hi]))
    return profile.frame_to_time(best)
