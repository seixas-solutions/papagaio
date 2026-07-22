"""Tunable configuration for the Papagaio pipeline.

Defaults are deliberately conservative: it is much worse to butcher a good take
than to leave one "é" in place. Every threshold can be overridden from a TOML
file (``--config papagaio.toml``) or from CLI flags.
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

__all__ = ["ASRConfig", "DetectionConfig", "EditingConfig", "PapagaioConfig"]


class ASRConfig(BaseModel):
    backend: str = Field(
        default="mlx-whisper",
        description="ASR backend id: 'mlx-whisper' or 'faster-whisper'.",
    )
    model: str = Field(
        default="mlx-community/whisper-large-v3-turbo",
        description="Model repo/id passed to the backend.",
    )
    language: str | None = Field(
        default=None,
        description="ISO code ('pt', 'en'). None = auto-detect.",
    )
    word_timestamps: bool = True
    initial_prompt: str | None = None
    # Whisper suppresses/normalizes fillers by default; we need them verbatim.
    condition_on_previous_text: bool = False
    temperature: float = 0.0


class DetectionConfig(BaseModel):
    # --- Fillers ---
    remove_fillers: bool = True
    filler_languages: list[str] = Field(default_factory=lambda: ["pt", "en"])
    extra_fillers: list[str] = Field(
        default_factory=list,
        description="User-supplied filler words/phrases, matched case-insensitively.",
    )
    protected_words: list[str] = Field(
        default_factory=list,
        description="Never remove these, even if they look like fillers.",
    )
    max_filler_duration: float = Field(
        default=1.5,
        description="Filler candidates longer than this are ignored (likely a misalignment).",
    )

    # --- Repetitions / stutters ---
    remove_repetitions: bool = True
    repetition_max_gap: float = Field(
        default=0.45,
        description="Max silence (s) between two identical words to count as a stutter.",
    )
    stutter_min_prefix: int = Field(
        default=2,
        description="Min shared prefix length for fragment-style stutters ('co- comida').",
    )
    max_repetition_span: int = Field(
        default=4,
        description="Longest n-gram checked for phrase-level repetition.",
    )

    # --- Silences ---
    trim_silences: bool = True
    max_silence: float = Field(
        default=0.9,
        description="Pauses longer than this get shortened.",
    )
    target_silence: float = Field(
        default=0.35,
        description="Length a trimmed pause is reduced to.",
    )
    keep_breath_padding: float = Field(
        default=0.06,
        description="Audio left on each side of a cut so breaths stay natural.",
    )

    # --- Pace ---
    fix_fast_speech: bool = False
    max_syllables_per_second: float = Field(
        default=6.5,
        description="Above this rate a segment is slowed down.",
    )
    target_syllables_per_second: float = 5.5
    min_fast_segment: float = Field(
        default=1.0,
        description="Ignore fast bursts shorter than this (s).",
    )

    # --- ASR confidence ---
    flag_low_confidence: bool = True
    low_confidence_threshold: float = 0.45


class EditingConfig(BaseModel):
    crossfade_ms: float = Field(
        default=18.0,
        description="Equal-power crossfade applied at every splice point.",
    )
    snap_to_zero_crossing: bool = True
    zero_crossing_search_ms: float = 6.0
    max_stretch_factor: float = Field(
        default=1.6,
        description="Hard clamp on time-stretch to avoid WSOLA artifacts.",
    )
    min_stretch_factor: float = 0.7
    wsola_window_ms: float = 40.0
    wsola_overlap: float = 0.5
    wsola_search_ms: float = 10.0
    normalize_output: bool = False
    output_sample_rate: int | None = Field(
        default=None,
        description="None keeps the source rate.",
    )


class PapagaioConfig(BaseModel):
    asr: ASRConfig = Field(default_factory=ASRConfig)
    detection: DetectionConfig = Field(default_factory=DetectionConfig)
    editing: EditingConfig = Field(default_factory=EditingConfig)
    # Internal working rate for analysis; output keeps the source rate.
    analysis_sample_rate: int = 16_000
    cache_dir: Path = Field(default_factory=lambda: Path.home() / ".cache" / "papagaio")

    @classmethod
    def load(cls, path: str | Path | None = None) -> PapagaioConfig:
        """Load from a TOML file, falling back to defaults when `path` is None."""
        if path is None:
            return cls()
        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Config file not found: {p}")
        with p.open("rb") as fh:
            data: dict[str, Any] = tomllib.load(fh)
        # Allow either a flat file or a [tool.papagaio] table.
        if "tool" in data and "papagaio" in data["tool"]:
            data = data["tool"]["papagaio"]
        return cls.model_validate(data)
