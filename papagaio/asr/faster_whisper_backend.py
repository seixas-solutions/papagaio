"""CTranslate2 / faster-whisper backend.

Not the primary path on Apple Silicon (it is CPU-only there — MLX is much
faster), but it keeps Papagaio usable on Intel Macs, Linux and CI runners.
"""

from __future__ import annotations

from pathlib import Path

from ..config import ASRConfig
from ..types import Transcript
from ..utils.audio_io import AudioBuffer, load_audio, probe_duration
from ..utils.device import has_module
from ..utils.logger import get_logger
from .base import ASRBackend, normalize_whisper_result

log = get_logger(__name__)

__all__ = ["FasterWhisperBackend"]


class FasterWhisperBackend(ASRBackend):
    name = "faster-whisper"

    def __init__(self, config: ASRConfig) -> None:
        super().__init__(config)
        self._model = None

    def is_available(self) -> bool:
        return has_module("faster_whisper")

    def _load(self):
        if self._model is None:
            if not self.is_available():
                raise RuntimeError(
                    "faster-whisper backend unavailable. Install it with:\n"
                    "    pip install faster-whisper"
                )
            from faster_whisper import WhisperModel

            # faster-whisper uses bare model names ("large-v3"), not MLX repo ids.
            model_id = self.config.model.split("/")[-1].removeprefix("whisper-")
            self._model = WhisperModel(model_id, device="cpu", compute_type="int8")
            log.debug("faster-whisper loaded (model=%s)", model_id)
        return self._model

    def transcribe(self, audio: str | Path | AudioBuffer) -> Transcript:
        model = self._load()

        if isinstance(audio, AudioBuffer):
            duration = audio.duration
            source = audio.mono()
        else:
            path = Path(audio)
            duration = probe_duration(path)
            source = load_audio(path, sample_rate=16_000, mono=True).samples

        segments, info = model.transcribe(
            source,
            language=self.config.language,
            word_timestamps=self.config.word_timestamps,
            condition_on_previous_text=self.config.condition_on_previous_text,
            initial_prompt=self.config.initial_prompt,
            temperature=self.config.temperature,
        )

        # faster-whisper streams generators; materialize into the Whisper dict shape.
        raw = {
            "language": info.language,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "words": [
                        {
                            "word": w.word,
                            "start": w.start,
                            "end": w.end,
                            "probability": w.probability,
                        }
                        for w in (seg.words or [])
                    ],
                }
                for seg in segments
            ],
        }
        return normalize_whisper_result(raw, self.config.model, duration)
