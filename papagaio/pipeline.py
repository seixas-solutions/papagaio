"""End-to-end orchestration: audio in, refined audio out.

    load → transcribe → align hygiene → detect → (optional LLM review)
         → plan → render → write + sidecars

Each stage is separately callable, so a caller can stop after detection to
inspect an edit plan, tweak it, and render it later.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .asr import ASRBackend, get_backend, sanitize_timestamps
from .audio.editor import render_plan
from .audio.planner import build_edit_plan
from .config import PapagaioConfig
from .nlp.detector import DisfluencyDetector, DisfluencyReport
from .nlp.llm_reviewer import LLMReviewer
from .types import EditPlan, Transcript
from .utils.audio_io import AudioBuffer, load_audio, save_audio
from .utils.logger import get_logger
from .utils.timeline import remap_transcript

log = get_logger(__name__)

__all__ = ["PipelineResult", "Pipeline"]


@dataclass(slots=True)
class PipelineResult:
    """Everything a run produced, including intermediate artifacts."""

    source: Path
    output: Path | None
    transcript: Transcript
    report: DisfluencyReport
    plan: EditPlan
    edited_transcript: Transcript | None = None
    sidecars: dict[str, Path] = field(default_factory=dict)

    @property
    def source_duration(self) -> float:
        return self.report.source_duration

    @property
    def output_duration(self) -> float:
        return self.plan.estimated_duration()

    @property
    def time_saved(self) -> float:
        return max(0.0, self.source_duration - self.output_duration)

    def summary(self) -> dict[str, Any]:
        return {
            "source": str(self.source),
            "output": str(self.output) if self.output else None,
            "source_duration": round(self.source_duration, 2),
            "output_duration": round(self.output_duration, 2),
            "time_saved": round(self.time_saved, 2),
            "language": self.report.language,
            "counts": self.report.counts,
            "edit_ops": len(self.plan.ops),
        }


class Pipeline:
    """The Papagaio processing pipeline."""

    def __init__(self, config: PapagaioConfig | None = None) -> None:
        self.config = config or PapagaioConfig()
        # Resolved on first use so constructing a Pipeline never touches MLX.
        self._backend: ASRBackend | None = None

    # --- Stages --------------------------------------------------------------

    def load(self, path: str | Path) -> AudioBuffer:
        """Load source audio at its native rate (edits are rendered at full quality)."""
        return load_audio(path)

    def transcribe(self, audio: AudioBuffer) -> Transcript:
        """Transcribe and clean up the word alignment."""
        if self._backend is None:
            self._backend = get_backend(self.config.asr)
            log.info("ASR backend: %s", self._backend.name)
        transcript = self._backend.transcribe(audio)
        return sanitize_timestamps(transcript)

    def detect(self, transcript: Transcript, use_llm: bool = False) -> DisfluencyReport:
        """Run rule-based detection, optionally arbitrated by a local LLM."""
        report = DisfluencyDetector(self.config.detection).detect(transcript)
        if use_llm:
            if not LLMReviewer.is_available():
                log.warning("--llm-review requested but mlx-lm is unavailable; skipping")
            else:
                report.items = LLMReviewer().review(report.items, transcript)
        return report

    def plan(
        self,
        report: DisfluencyReport,
        audio: AudioBuffer | None = None,
        min_confidence: float = 0.5,
    ) -> EditPlan:
        """Compile detections into an edit plan, snapping cuts to silence."""
        return build_edit_plan(
            report,
            self.config.detection,
            self.config.editing,
            samples=audio.samples if audio is not None else None,
            sample_rate=audio.sample_rate if audio is not None else None,
            min_confidence=min_confidence,
        )

    def render(self, audio: AudioBuffer, plan: EditPlan) -> AudioBuffer:
        """Apply the plan to the audio."""
        return render_plan(audio, plan, self.config.editing)

    # --- Full run ------------------------------------------------------------

    def run(
        self,
        source: str | Path,
        output: str | Path | None = None,
        dry_run: bool = False,
        use_llm: bool = False,
        min_confidence: float = 0.5,
        write_sidecars: bool = True,
    ) -> PipelineResult:
        """Process `source` end to end.

        Args:
            source: Input audio or video file.
            output: Destination path. Defaults to ``<source>.papagaio.wav``.
            dry_run: Analyze and plan, but write no audio. The returned plan is
                still complete — this is the "show me what you'd cut" mode.
            use_llm: Arbitrate ambiguous detections with a local LLM.
            min_confidence: Detections below this are reported, not applied.
            write_sidecars: Also write transcript/report/plan JSON next to the output.
        """
        src = Path(source).expanduser()
        audio = self.load(src)
        log.info("source: %s (%.1fs, %d ch @ %d Hz)", src.name, audio.duration,
                 audio.channels, audio.sample_rate)

        transcript = self.transcribe(audio)
        report = self.detect(transcript, use_llm=use_llm)
        plan = self.plan(report, audio, min_confidence=min_confidence)

        result = PipelineResult(
            source=src,
            output=None,
            transcript=transcript,
            report=report,
            plan=plan,
        )

        if dry_run:
            log.info("dry run — no audio written")
            return result

        out_path = Path(output).expanduser() if output else src.with_suffix(".papagaio.wav")
        edited = self.render(audio, plan)

        if self.config.editing.output_sample_rate:
            from .utils.audio_io import resample

            target = self.config.editing.output_sample_rate
            edited = edited.copy_with(
                resample(edited.samples, edited.sample_rate, target), target
            )

        save_audio(out_path, edited)
        result.output = out_path
        result.edited_transcript = remap_transcript(transcript, plan)
        log.info("wrote %s (%.1fs, %.1fs saved)", out_path.name, edited.duration,
                 result.time_saved)

        if write_sidecars:
            result.sidecars = self.write_sidecars(result, out_path)
        return result

    # --- Artifacts -----------------------------------------------------------

    @staticmethod
    def write_sidecars(result: PipelineResult, output: Path) -> dict[str, Path]:
        """Write transcript / report / plan JSON alongside the rendered audio."""
        stem = output.with_suffix("")
        artifacts = {
            "transcript": (stem.with_name(f"{stem.name}.transcript.json"),
                           result.transcript.to_dict()),
            "report": (stem.with_name(f"{stem.name}.report.json"), result.report.to_dict()),
            "plan": (stem.with_name(f"{stem.name}.plan.json"), result.plan.to_dict()),
        }
        if result.edited_transcript is not None:
            artifacts["edited_transcript"] = (
                stem.with_name(f"{stem.name}.edited.json"),
                result.edited_transcript.to_dict(),
            )

        written: dict[str, Path] = {}
        for key, (path, data) in artifacts.items():
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
            written[key] = path
        log.debug("sidecars: %s", ", ".join(p.name for p in written.values()))
        return written
