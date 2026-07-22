"""Pitch-preserving time-stretching (WSOLA).

Waveform Similarity Overlap-Add resamples the *time axis* while leaving the
spectrum untouched, so a slowed-down sentence keeps the speaker's pitch and
timbre exactly. It beats a phase vocoder on speech: no phasiness, no transient
smearing on plosives — at the cost of being useless on polyphonic music, which
is not our problem.

The core idea: to emit output frame *m*, don't blindly read input at ``m·Ha``.
Search ±Δ around that point for the window that best correlates with the
waveform that would *naturally* have followed the previous frame. Overlapping
similar waveforms is what keeps the periodicity of voiced speech intact.

For multichannel input, offsets are computed once on the mono downmix and
applied identically to every channel — computing them per channel would shift
channels independently and collapse the stereo image.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import correlate

from ..utils.logger import get_logger

log = get_logger(__name__)

__all__ = ["wsola", "time_stretch"]

_EPS = 1e-9


def time_stretch(
    samples: np.ndarray,
    sample_rate: int,
    factor: float,
    window_ms: float = 40.0,
    overlap: float = 0.5,
    search_ms: float = 10.0,
) -> np.ndarray:
    """Stretch `samples` in time by `factor` without changing pitch.

    Args:
        samples: float32, ``(n,)`` or ``(n, channels)``.
        sample_rate: Sample rate in Hz.
        factor: Output/input duration ratio. ``>1`` slows down, ``<1`` speeds up.
        window_ms: WSOLA window length. 40 ms comfortably spans two pitch periods
            of an adult voice (down to ~50 Hz f0).
        overlap: Fraction of the window that overlaps between output frames.
        search_ms: Half-width of the similarity search.

    Returns:
        Stretched audio with the same dtype and channel layout as the input.
    """
    if abs(factor - 1.0) < 1e-3 or samples.size == 0:
        return samples.astype(np.float32, copy=False)

    if samples.ndim == 1:
        return wsola(samples, sample_rate, factor, window_ms, overlap, search_ms)

    mono = samples.mean(axis=1).astype(np.float32)
    offsets, params = _plan_offsets(mono, sample_rate, factor, window_ms, overlap, search_ms)
    channels = [
        _render(np.ascontiguousarray(samples[:, c], dtype=np.float32), offsets, params)
        for c in range(samples.shape[1])
    ]
    length = min(c.shape[0] for c in channels)
    return np.stack([c[:length] for c in channels], axis=1)


def wsola(
    samples: np.ndarray,
    sample_rate: int,
    factor: float,
    window_ms: float = 40.0,
    overlap: float = 0.5,
    search_ms: float = 10.0,
) -> np.ndarray:
    """Single-channel WSOLA. See :func:`time_stretch`."""
    x = np.ascontiguousarray(samples, dtype=np.float32)
    if abs(factor - 1.0) < 1e-3 or x.size == 0:
        return x
    offsets, params = _plan_offsets(x, sample_rate, factor, window_ms, overlap, search_ms)
    return _render(x, offsets, params)


def _plan_offsets(
    x: np.ndarray,
    sample_rate: int,
    factor: float,
    window_ms: float,
    overlap: float,
    search_ms: float,
) -> tuple[np.ndarray, dict]:
    """Compute the per-frame read positions that maximize waveform similarity."""
    n_window = max(64, int(sample_rate * window_ms / 1000.0))
    # Force an even window so the Hann halves line up exactly at 50% overlap.
    n_window -= n_window % 2
    hop_syn = max(1, int(n_window * (1.0 - overlap)))
    hop_ana = max(1, round(hop_syn / factor))
    search = max(1, int(sample_rate * search_ms / 1000.0))

    n_frames = max(1, int((len(x) - n_window) / hop_ana))
    window = np.hanning(n_window).astype(np.float32)

    offsets = np.zeros(n_frames, dtype=np.int64)
    delta = 0

    for m in range(n_frames):
        read = m * hop_ana + delta
        read = int(np.clip(read, 0, max(0, len(x) - n_window)))
        offsets[m] = read

        if m == n_frames - 1:
            break

        # The waveform that would follow if we simply kept reading forward.
        target_start = read + hop_syn
        target = _slice(x, target_start, n_window)

        # Search around the next nominal analysis position for the best match.
        nominal = (m + 1) * hop_ana
        lo = int(np.clip(nominal - search, 0, max(0, len(x) - n_window)))
        hi = int(np.clip(nominal + search, 0, max(0, len(x) - n_window)))
        if hi <= lo:
            delta = 0
            continue

        region = _slice(x, lo, (hi - lo) + n_window)
        best_local = _best_match(region, target, n_window)
        delta = (lo + best_local) - nominal

    params = {
        "n_window": n_window,
        "hop_syn": hop_syn,
        "window": window,
        "out_len": (n_frames - 1) * hop_syn + n_window,
    }
    return offsets, params


def _best_match(region: np.ndarray, target: np.ndarray, n_window: int) -> int:
    """Index within `region` whose window best correlates with `target`.

    Uses *normalized* cross-correlation: raw correlation would systematically
    prefer loud candidates over well-aligned ones, which shows up as a pumping
    artifact across syllable boundaries.
    """
    n_candidates = len(region) - n_window + 1
    if n_candidates <= 1:
        return 0

    corr = correlate(region, target, mode="valid")[:n_candidates]
    # Sliding energy of each candidate window, for the normalization term.
    energy = np.convolve(region.astype(np.float64) ** 2, np.ones(n_window), mode="valid")
    energy = energy[:n_candidates]
    norm = np.sqrt(energy + _EPS)
    return int(np.argmax(corr / norm))


def _slice(x: np.ndarray, start: int, length: int) -> np.ndarray:
    """Read `length` samples from `start`, zero-padding past the end."""
    start = max(0, start)
    chunk = x[start : start + length]
    if len(chunk) < length:
        chunk = np.pad(chunk, (0, length - len(chunk)))
    return chunk


def _render(x: np.ndarray, offsets: np.ndarray, params: dict) -> np.ndarray:
    """Overlap-add the planned frames, normalizing by the window envelope.

    The envelope accumulator matters: WSOLA's per-frame offsets break the exact
    constant-overlap-add property of the Hann window, so dividing by the summed
    window is what prevents low-frequency amplitude ripple.
    """
    n_window: int = params["n_window"]
    hop_syn: int = params["hop_syn"]
    window: np.ndarray = params["window"]
    out_len: int = params["out_len"]

    out = np.zeros(out_len + n_window, dtype=np.float64)
    envelope = np.zeros_like(out)

    for m, read in enumerate(offsets):
        write = m * hop_syn
        grain = _slice(x, int(read), n_window) * window
        out[write : write + n_window] += grain
        envelope[write : write + n_window] += window

    # Only normalize where the envelope is meaningful; the ramps at both ends
    # are left alone so the result fades in/out rather than exploding.
    safe = envelope > 1e-3
    out[safe] /= envelope[safe]
    return out[:out_len].astype(np.float32)
