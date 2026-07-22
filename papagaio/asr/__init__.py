"""Transcription and word-level alignment."""

from __future__ import annotations

from ..config import ASRConfig
from ..utils.logger import get_logger
from .aligner import refine_boundaries_with_energy, sanitize_timestamps, word_gaps
from .base import ASRBackend, normalize_whisper_result
from .faster_whisper_backend import FasterWhisperBackend
from .mlx_whisper_backend import MLXWhisperBackend

log = get_logger(__name__)

BACKENDS: dict[str, type[ASRBackend]] = {
    MLXWhisperBackend.name: MLXWhisperBackend,
    FasterWhisperBackend.name: FasterWhisperBackend,
}

__all__ = [
    "ASRBackend",
    "MLXWhisperBackend",
    "FasterWhisperBackend",
    "BACKENDS",
    "get_backend",
    "sanitize_timestamps",
    "refine_boundaries_with_energy",
    "word_gaps",
    "normalize_whisper_result",
]


def get_backend(config: ASRConfig, allow_fallback: bool = True) -> ASRBackend:
    """Instantiate the configured backend.

    With `allow_fallback`, an unavailable primary backend degrades to any other
    registered backend that *is* available rather than failing outright — useful
    when the same config travels between a Mac and CI.
    """
    requested = config.backend
    if requested not in BACKENDS:
        raise ValueError(
            f"Unknown ASR backend {requested!r}. Available: {', '.join(sorted(BACKENDS))}"
        )

    backend = BACKENDS[requested](config)
    if backend.is_available():
        return backend

    if not allow_fallback:
        raise RuntimeError(f"ASR backend {requested!r} is not available on this machine.")

    for name, cls in BACKENDS.items():
        if name == requested:
            continue
        candidate = cls(config)
        if candidate.is_available():
            log.warning("backend %r unavailable — falling back to %r", requested, name)
            return candidate

    raise RuntimeError(
        "No ASR backend available. On Apple Silicon:  pip install 'papagaio[mlx]'\n"
        "Elsewhere:  pip install faster-whisper\n"
        "Run `papagaio doctor` for details."
    )
