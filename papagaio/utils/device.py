"""Hardware / dependency probing.

Papagaio targets Apple Silicon first, but must stay importable elsewhere so the
NLP and DSP layers can be unit-tested on any machine.
"""

from __future__ import annotations

import importlib.util
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from functools import cache, lru_cache

__all__ = ["DeviceInfo", "detect_device", "has_module", "ffmpeg_available", "require_ffmpeg"]


@cache
def has_module(name: str) -> bool:
    """True if `name` can be imported without actually importing it."""
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@lru_cache(maxsize=1)
def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def require_ffmpeg() -> str:
    """Return the ffmpeg path or raise with an actionable message."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError(
            "ffmpeg not found on PATH. Install it with:  brew install ffmpeg"
        )
    return path


@lru_cache(maxsize=1)
def _unified_memory_gb() -> float | None:
    if platform.system() != "Darwin":
        return None
    try:
        out = subprocess.run(
            ["sysctl", "-n", "hw.memsize"],
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        return round(int(out.stdout.strip()) / (1024**3), 1)
    except (subprocess.SubprocessError, ValueError, OSError):
        return None


@dataclass(slots=True)
class DeviceInfo:
    system: str
    machine: str
    python_version: str
    is_apple_silicon: bool
    memory_gb: float | None
    has_mlx: bool
    has_mlx_whisper: bool
    has_mlx_lm: bool
    has_torch: bool
    has_ffmpeg: bool
    notes: list[str] = field(default_factory=list)

    @property
    def accelerated(self) -> bool:
        """True when the MLX/Metal fast path is usable."""
        return self.is_apple_silicon and self.has_mlx

    @property
    def preferred_asr_backend(self) -> str:
        if self.accelerated and self.has_mlx_whisper:
            return "mlx-whisper"
        if has_module("faster_whisper"):
            return "faster-whisper"
        return "none"

    def as_rows(self) -> list[tuple[str, str]]:
        """(label, value) pairs for `papagaio doctor`."""
        ok = lambda b: "[green]yes[/green]" if b else "[red]no[/red]"  # noqa: E731
        return [
            ("Platform", f"{self.system} / {self.machine}"),
            ("Python", self.python_version),
            ("Apple Silicon", ok(self.is_apple_silicon)),
            ("Unified memory", f"{self.memory_gb} GB" if self.memory_gb else "unknown"),
            ("mlx", ok(self.has_mlx)),
            ("mlx-whisper", ok(self.has_mlx_whisper)),
            ("mlx-lm", ok(self.has_mlx_lm)),
            ("torch", ok(self.has_torch)),
            ("ffmpeg", ok(self.has_ffmpeg)),
            ("ASR backend", self.preferred_asr_backend),
        ]


@lru_cache(maxsize=1)
def detect_device() -> DeviceInfo:
    """Probe the machine once and cache the result."""
    system = platform.system()
    machine = platform.machine()
    is_apple_silicon = system == "Darwin" and machine == "arm64"

    info = DeviceInfo(
        system=system,
        machine=machine,
        python_version=platform.python_version(),
        is_apple_silicon=is_apple_silicon,
        memory_gb=_unified_memory_gb(),
        has_mlx=has_module("mlx"),
        has_mlx_whisper=has_module("mlx_whisper"),
        has_mlx_lm=has_module("mlx_lm"),
        has_torch=has_module("torch"),
        has_ffmpeg=ffmpeg_available(),
    )

    if is_apple_silicon and not info.has_mlx:
        info.notes.append("Apple Silicon detected but MLX is missing: pip install 'papagaio[mlx]'")
    if not is_apple_silicon:
        info.notes.append("Not on Apple Silicon — MLX paths are unavailable; use a CPU backend.")
    if not info.has_ffmpeg:
        info.notes.append("ffmpeg missing: brew install ffmpeg")
    if info.memory_gb is not None and info.memory_gb < 16:
        info.notes.append("<16 GB unified memory: prefer whisper-large-v3-turbo or a distil model.")

    return info
