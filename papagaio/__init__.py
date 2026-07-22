"""Papagaio — local-first AI speech refinement.

Transcribes spoken audio, finds disfluencies (fillers, stutters, repetitions,
dead air, rushed delivery) and renders a cleaned-up version that still sounds
like the original speaker.

Typical use::

    from papagaio import Pipeline, PapagaioConfig

    result = Pipeline(PapagaioConfig()).run("talk.m4a", "talk.clean.wav")
    print(result.summary())

Heavy backends (MLX, Whisper models) are imported lazily, so importing this
package stays fast and works on machines without Apple Silicon.
"""

from __future__ import annotations

__version__ = "0.1.0"

from .config import ASRConfig, DetectionConfig, EditingConfig, PapagaioConfig
from .pipeline import Pipeline, PipelineResult
from .types import (
    Disfluency,
    DisfluencyKind,
    EditKind,
    EditOp,
    EditPlan,
    Segment,
    Transcript,
    Word,
)

__all__ = [
    "__version__",
    "Pipeline",
    "PipelineResult",
    "PapagaioConfig",
    "ASRConfig",
    "DetectionConfig",
    "EditingConfig",
    "Transcript",
    "Segment",
    "Word",
    "Disfluency",
    "DisfluencyKind",
    "EditPlan",
    "EditOp",
    "EditKind",
]
