"""Command-line interface.

    papagaio doctor                    # check the environment
    papagaio transcribe talk.m4a       # transcribe only
    papagaio detect talk.m4a           # analyze, print what would be cut
    papagaio process talk.m4a -o out.wav
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Annotated

import typer
from rich.table import Table

from . import __version__
from .config import PapagaioConfig
from .pipeline import Pipeline
from .types import DisfluencyKind
from .utils.device import detect_device
from .utils.logger import get_console, setup_logging

app = typer.Typer(
    name="papagaio",
    help="Local-first AI speech refinement for macOS / Apple Silicon.",
    add_completion=False,
    no_args_is_help=True,
)
console = get_console()

# Colour per disfluency kind, so scanning a long report is fast.
_KIND_STYLE = {
    DisfluencyKind.FILLER: "yellow",
    DisfluencyKind.REPETITION: "magenta",
    DisfluencyKind.STUTTER: "red",
    DisfluencyKind.FALSE_START: "bright_magenta",
    DisfluencyKind.LONG_SILENCE: "blue",
    DisfluencyKind.FAST_SPEECH: "cyan",
    DisfluencyKind.LOW_CONFIDENCE: "bright_black",
}


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"papagaio {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Debug logging.")] = False,
    quiet: Annotated[bool, typer.Option("--quiet", "-q", help="Warnings and errors only.")] = False,
    version: Annotated[
        bool | None,
        typer.Option("--version", callback=_version_callback, is_eager=True),
    ] = None,
) -> None:
    """Shared options for every subcommand."""
    level = logging.DEBUG if verbose else logging.WARNING if quiet else logging.INFO
    setup_logging(level)


def _load_config(
    config_path: Path | None,
    language: str | None = None,
    model: str | None = None,
) -> PapagaioConfig:
    cfg = PapagaioConfig.load(config_path)
    if language:
        cfg.asr.language = language
    if model:
        cfg.asr.model = model
    return cfg


def _format_time(seconds: float) -> str:
    m, s = divmod(seconds, 60)
    return f"{int(m):d}:{s:05.2f}"


# --- doctor -------------------------------------------------------------------


@app.command()
def doctor() -> None:
    """Check hardware, dependencies and model availability."""
    info = detect_device()

    table = Table(title="Papagaio environment", show_header=False, title_style="bold")
    table.add_column("Check", style="bold")
    table.add_column("Value")
    for label, value in info.as_rows():
        table.add_row(label, value)
    console.print(table)

    for note in info.notes:
        console.print(f"  [yellow]•[/yellow] {note}")

    if info.preferred_asr_backend == "none":
        console.print("\n[red]No ASR backend available.[/red] Papagaio cannot transcribe yet.")
        raise typer.Exit(code=1)
    console.print(f"\n[green]Ready.[/green] Using [bold]{info.preferred_asr_backend}[/bold].")


# --- transcribe ---------------------------------------------------------------


@app.command()
def transcribe(
    source: Annotated[Path, typer.Argument(help="Audio or video file.", exists=True)],
    output: Annotated[
        Path | None, typer.Option("--output", "-o", help="Write transcript JSON here.")
    ] = None,
    language: Annotated[
        str | None, typer.Option("--language", "-l", help="ISO code, e.g. 'pt'. Auto if unset.")
    ] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    text_only: Annotated[bool, typer.Option("--text", help="Print plain text only.")] = False,
) -> None:
    """Transcribe SOURCE with word-level timestamps."""
    pipeline = Pipeline(_load_config(config, language, model))
    transcript = pipeline.transcribe(pipeline.load(source))

    if text_only:
        typer.echo(transcript.text)
    elif output:
        output.write_text(
            json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        console.print(f"[green]wrote[/green] {output}")
    else:
        typer.echo(json.dumps(transcript.to_dict(), ensure_ascii=False, indent=2))


# --- detect -------------------------------------------------------------------


@app.command()
def detect(
    source: Annotated[Path, typer.Argument(help="Audio or video file.", exists=True)],
    language: Annotated[str | None, typer.Option("--language", "-l")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    llm_review: Annotated[
        bool, typer.Option("--llm-review", help="Arbitrate ambiguous hits with a local LLM.")
    ] = False,
    as_json: Annotated[bool, typer.Option("--json", help="Emit the report as JSON.")] = False,
    limit: Annotated[int, typer.Option("--limit", help="Max rows in the table. 0 = all.")] = 40,
) -> None:
    """Analyze SOURCE and report every disfluency found, without editing."""
    pipeline = Pipeline(_load_config(config, language, model))
    audio = pipeline.load(source)
    transcript = pipeline.transcribe(audio)
    report = pipeline.detect(transcript, use_llm=llm_review)

    if as_json:
        typer.echo(json.dumps(report.to_dict(), ensure_ascii=False, indent=2))
        return

    _print_report(report, limit)


def _print_report(report, limit: int) -> None:
    if not report.items:
        console.print("[green]No disfluencies detected.[/green]")
        return

    table = Table(title=f"Disfluencies — {report.language}", title_style="bold")
    table.add_column("Time", style="dim", no_wrap=True)
    table.add_column("Dur", justify="right", style="dim")
    table.add_column("Kind")
    table.add_column("Text")
    table.add_column("Conf", justify="right")
    table.add_column("Reason", style="dim")

    shown = report.items if limit <= 0 else report.items[:limit]
    for d in shown:
        style = _KIND_STYLE.get(d.kind, "white")
        table.add_row(
            _format_time(d.start),
            f"{d.duration:.2f}s",
            f"[{style}]{d.kind.value}[/{style}]",
            (d.text[:40] + "…") if len(d.text) > 41 else d.text,
            f"{d.confidence:.2f}",
            d.reason[:44],
        )
    console.print(table)

    if limit > 0 and len(report.items) > limit:
        console.print(f"[dim]… {len(report.items) - limit} more (use --limit 0)[/dim]")

    counts = ", ".join(f"{k}={v}" for k, v in sorted(report.counts.items()))
    console.print(
        f"\n[bold]{len(report.items)}[/bold] detections ({counts})\n"
        f"Removable: [bold]{report.removable_duration:.1f}s[/bold] "
        f"of {report.source_duration:.1f}s "
        f"([bold]{100 * report.removable_duration / max(report.source_duration, 1e-9):.1f}%[/bold])"
    )


# --- process ------------------------------------------------------------------


@app.command()
def process(
    source: Annotated[Path, typer.Argument(help="Audio or video file.", exists=True)],
    output: Annotated[
        Path | None,
        typer.Option("--output", "-o", help="Output audio. Default: <source>.papagaio.wav"),
    ] = None,
    language: Annotated[str | None, typer.Option("--language", "-l")] = None,
    model: Annotated[str | None, typer.Option("--model", "-m")] = None,
    config: Annotated[Path | None, typer.Option("--config", "-c")] = None,
    dry_run: Annotated[
        bool, typer.Option("--dry-run", help="Plan the edit but write no audio.")
    ] = False,
    llm_review: Annotated[bool, typer.Option("--llm-review")] = False,
    min_confidence: Annotated[
        float,
        typer.Option(
            "--min-confidence", help="Only apply detections above this.", min=0.0, max=1.0
        ),
    ] = 0.5,
    keep_fillers: Annotated[bool, typer.Option("--keep-fillers")] = False,
    keep_silences: Annotated[bool, typer.Option("--keep-silences")] = False,
    keep_repetitions: Annotated[bool, typer.Option("--keep-repetitions")] = False,
    fix_pace: Annotated[
        bool, typer.Option("--fix-pace", help="Slow down bursts of fast speech (WSOLA).")
    ] = False,
    no_sidecars: Annotated[
        bool, typer.Option("--no-sidecars", help="Skip transcript/report/plan JSON.")
    ] = False,
) -> None:
    """Transcribe, detect and render a cleaned-up version of SOURCE."""
    cfg = _load_config(config, language, model)
    if keep_fillers:
        cfg.detection.remove_fillers = False
    if keep_silences:
        cfg.detection.trim_silences = False
    if keep_repetitions:
        cfg.detection.remove_repetitions = False
    if fix_pace:
        cfg.detection.fix_fast_speech = True

    result = Pipeline(cfg).run(
        source,
        output=output,
        dry_run=dry_run,
        use_llm=llm_review,
        min_confidence=min_confidence,
        write_sidecars=not no_sidecars,
    )

    _print_report(result.report, limit=25)

    summary = Table(show_header=False, box=None)
    summary.add_column(style="bold")
    summary.add_column()
    summary.add_row("Source", f"{result.source_duration:.1f}s")
    summary.add_row("Output", f"{result.output_duration:.1f}s")
    summary.add_row(
        "Saved",
        f"{result.time_saved:.1f}s "
        f"({100 * result.time_saved / max(result.source_duration, 1e-9):.1f}%)",
    )
    summary.add_row("Edits", str(len(result.plan.ops)))
    console.print()
    console.print(summary)

    if dry_run:
        console.print("\n[yellow]Dry run — no audio written.[/yellow]")
    elif result.output:
        console.print(f"\n[green]Wrote[/green] {result.output}")
        for name, path in result.sidecars.items():
            console.print(f"  [dim]{name}: {path.name}[/dim]")


if __name__ == "__main__":  # pragma: no cover
    app()
