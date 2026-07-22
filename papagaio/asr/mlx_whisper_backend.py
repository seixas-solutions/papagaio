"""MLX-Whisper backend — the primary path on Apple Silicon.

Runs Whisper natively on the Metal GPU through MLX, using unified memory (no
host↔device copies). ``whisper-large-v3-turbo`` is the default: near-large-v3
accuracy at roughly 8× the speed, and it comfortably fits in 16 GB.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..config import ASRConfig
from ..types import Transcript
from ..utils.audio_io import AudioBuffer, load_audio, probe_duration, to_mono
from ..utils.device import detect_device, has_module
from ..utils.logger import get_logger
from .base import ASRBackend, normalize_whisper_result

log = get_logger(__name__)

# Whisper's own front-end always operates at 16 kHz.
WHISPER_SAMPLE_RATE = 16_000

__all__ = ["MLXWhisperBackend"]


class MLXWhisperBackend(ASRBackend):
    """Word-level transcription via `mlx_whisper`."""

    name = "mlx-whisper"

    def __init__(self, config: ASRConfig) -> None:
        super().__init__(config)
        self._module = None

    def is_available(self) -> bool:
        device = detect_device()
        return device.is_apple_silicon and has_module("mlx") and has_module("mlx_whisper")

    def _load(self):
        """Import mlx_whisper lazily so the package imports on non-Mac machines."""
        if self._module is None:
            if not self.is_available():
                raise RuntimeError(
                    "mlx-whisper backend unavailable. It needs Apple Silicon plus:\n"
                    "    pip install 'papagaio[mlx]'\n"
                    "Run `papagaio doctor` for a full diagnosis."
                )
            import mlx_whisper

            self._module = mlx_whisper
            log.debug("mlx_whisper loaded (model=%s)", self.config.model)
        return self._module

    def transcribe(self, audio: str | Path | AudioBuffer) -> Transcript:
        mlx_whisper = self._load()

        if isinstance(audio, AudioBuffer):
            duration = audio.duration
            samples = _prepare(audio)
        else:
            path = Path(audio)
            duration = probe_duration(path)
            samples = _prepare(load_audio(path, sample_rate=WHISPER_SAMPLE_RATE, mono=True))

        log.info(
            "transcribing %.1fs with %s (lang=%s)",
            duration,
            self.config.model,
            self.config.language or "auto",
        )

        result = mlx_whisper.transcribe(
            samples,
            path_or_hf_repo=self.config.model,
            language=self.config.language,
            word_timestamps=self.config.word_timestamps,
            condition_on_previous_text=self.config.condition_on_previous_text,
            initial_prompt=self.config.initial_prompt,
            temperature=self.config.temperature,
            verbose=None,
        )

        transcript = normalize_whisper_result(result, self.config.model, duration)
        log.info(
            "transcribed: %d segments, %d words, language=%s",
            len(transcript.segments),
            len(transcript.words),
            transcript.language,
        )
        return transcript


def _prepare(buffer: AudioBuffer) -> np.ndarray:
    """Mono float32 at 16 kHz — the only shape Whisper's front-end accepts."""
    samples = to_mono(buffer.samples)
    if buffer.sample_rate != WHISPER_SAMPLE_RATE:
        from ..utils.audio_io import resample

        samples = resample(samples, buffer.sample_rate, WHISPER_SAMPLE_RATE)
    return np.ascontiguousarray(samples, dtype=np.float32)
