"""Rendering: apply an :class:`~papagaio.types.EditPlan` to real samples.

Two things make the difference between an edit you hear and one you don't:

1. **Zero-crossing snapping.** Splicing at a non-zero sample creates a step
   discontinuity — a click with energy across the whole spectrum. Moving the
   boundary a few samples to the nearest zero crossing removes the step itself,
   rather than masking it.
2. **Equal-power crossfading.** Linear fades dip in perceived loudness at the
   midpoint, because two uncorrelated signals sum in power, not amplitude. The
   ``sin/cos`` pair keeps ``a² + b² = 1``, so the join holds a constant level.
"""

from __future__ import annotations

import numpy as np

from ..config import EditingConfig
from ..types import EditKind, EditPlan
from ..utils.audio_io import AudioBuffer
from ..utils.logger import get_logger
from .timestretch import time_stretch

log = get_logger(__name__)

__all__ = ["render_plan", "crossfade_concat", "snap_to_zero_crossing"]


def render_plan(
    buffer: AudioBuffer,
    plan: EditPlan,
    config: EditingConfig | None = None,
) -> AudioBuffer:
    """Apply `plan` to `buffer` and return the edited audio.

    The plan is consumed in source order: untouched material passes through,
    CUT regions are dropped, STRETCH regions are re-timed with WSOLA, and every
    resulting join is crossfaded.
    """
    cfg = config or EditingConfig()
    sr = buffer.sample_rate
    x = buffer.samples
    n = x.shape[0]

    if not plan.ops:
        log.info("empty edit plan — passing audio through unchanged")
        return buffer

    fade = int(sr * cfg.crossfade_ms / 1000.0)
    zc_search = int(sr * cfg.zero_crossing_search_ms / 1000.0)
    mono = buffer.mono() if x.ndim > 1 else x

    pieces: list[np.ndarray] = []
    cursor = 0  # sample index into the source
    dropped = 0

    def keep(piece: np.ndarray) -> None:
        """Append a piece, discarding slivers too short to splice cleanly.

        A fragment shorter than the crossfade cannot be faded in and back out;
        keeping one produces a click sandwiched between two ramps, which is
        worse than the few inaudible milliseconds lost by dropping it.
        """
        nonlocal dropped
        if piece.shape[0] == 0:
            return
        if piece.shape[0] < fade:
            dropped += piece.shape[0]
            return
        pieces.append(piece)

    for op in sorted(plan.ops, key=lambda o: o.start):
        start = round(op.start * sr)
        end = round(op.end * sr)
        start = max(cursor, min(start, n))
        end = max(start, min(end, n))

        # Never snap a boundary that sits at the very edge of the signal —
        # doing so would pull a head/tail cut inward and strand a sliver.
        if cfg.snap_to_zero_crossing:
            if start > 0:
                start = snap_to_zero_crossing(mono, start, zc_search)
            if end < n:
                end = snap_to_zero_crossing(mono, end, zc_search)
            start = max(cursor, min(start, n))
            end = max(start, min(end, n))

        if start > cursor:
            keep(x[cursor:start])

        if op.kind is EditKind.CUT:
            pass  # the region simply never enters `pieces`
        else:
            region = x[start:end]
            if region.shape[0] > 0:
                keep(
                    time_stretch(
                        region,
                        sr,
                        op.factor,
                        window_ms=cfg.wsola_window_ms,
                        overlap=cfg.wsola_overlap,
                        search_ms=cfg.wsola_search_ms,
                    )
                )

        cursor = end

    if cursor < n:
        keep(x[cursor:])

    if dropped:
        log.debug("dropped %d sliver samples (<%.0f ms) around splices", dropped,
                  cfg.crossfade_ms)

    if not pieces:
        log.warning("edit plan removed all audio — returning silence")
        empty = np.zeros((0,) if x.ndim == 1 else (0, x.shape[1]), dtype=np.float32)
        return buffer.copy_with(empty)

    out = crossfade_concat(pieces, fade)
    if cfg.normalize_output:
        out = _normalize(out)

    log.info(
        "rendered %.2fs → %.2fs across %d pieces",
        n / sr,
        out.shape[0] / sr,
        len(pieces),
    )
    return buffer.copy_with(out.astype(np.float32))


def snap_to_zero_crossing(mono: np.ndarray, index: int, search: int) -> int:
    """Nearest zero crossing to `index`, within ±`search` samples.

    Ties break toward the closer candidate; if no crossing exists in the window
    (e.g. a sustained DC-offset region), `index` is returned unchanged.
    """
    if search <= 0 or mono.size < 2:
        return index
    lo = max(1, index - search)
    hi = min(len(mono) - 1, index + search)
    if hi <= lo:
        return index

    segment = mono[lo - 1 : hi + 1]
    # Sign changes between consecutive samples.
    crossings = np.nonzero(np.diff(np.signbit(segment)))[0]
    if crossings.size == 0:
        return index
    absolute = crossings + lo
    return int(absolute[np.argmin(np.abs(absolute - index))])


def crossfade_concat(pieces: list[np.ndarray], fade: int) -> np.ndarray:
    """Concatenate `pieces`, equal-power crossfading each join.

    The overlap is clamped per join to half of the shorter neighbour, so short
    fragments cannot be faded into oblivion.
    """
    if not pieces:
        return np.zeros(0, dtype=np.float32)
    if len(pieces) == 1:
        return pieces[0].astype(np.float32, copy=False)

    out = pieces[0].astype(np.float32, copy=True)
    for nxt in pieces[1:]:
        nxt = nxt.astype(np.float32, copy=False)
        n_fade = min(fade, out.shape[0] // 2, nxt.shape[0] // 2)
        if n_fade < 2:
            out = np.concatenate([out, nxt], axis=0)
            continue

        t = np.linspace(0.0, np.pi / 2.0, n_fade, dtype=np.float32)
        fade_out = np.cos(t)
        fade_in = np.sin(t)
        if out.ndim > 1:  # broadcast the ramps across channels
            fade_out = fade_out[:, None]
            fade_in = fade_in[:, None]

        head = out[:-n_fade]
        joint = out[-n_fade:] * fade_out + nxt[:n_fade] * fade_in
        out = np.concatenate([head, joint, nxt[n_fade:]], axis=0)

    return out


def _normalize(samples: np.ndarray, target_peak: float = 0.97) -> np.ndarray:
    """Peak-normalize, leaving a little headroom for downstream encoders."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak <= 1e-6:
        return samples
    return (samples * (target_peak / peak)).astype(np.float32)
