"""Audio loading and writing.

Everything downstream assumes **float32, mono-or-multichannel, shape (n,) or
(n, channels)** at a known sample rate. `soundfile` handles WAV/FLAC/OGG
natively; anything else (mp4, m4a, mp3, mov) is decoded through ffmpeg.
"""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from .device import require_ffmpeg
from .logger import get_logger

log = get_logger(__name__)

__all__ = ["AudioBuffer", "load_audio", "save_audio", "to_mono", "resample", "probe_duration"]

# Extensions soundfile reads directly; the rest go through ffmpeg.
_NATIVE_SUFFIXES = {".wav", ".wave", ".flac", ".ogg", ".oga", ".opus", ".aiff", ".aif", ".aifc"}


@dataclass(slots=True)
class AudioBuffer:
    """Samples plus the metadata needed to render them back out."""

    samples: np.ndarray  # float32, (n,) mono or (n, channels)
    sample_rate: int
    source: Path | None = None

    @property
    def channels(self) -> int:
        return 1 if self.samples.ndim == 1 else self.samples.shape[1]

    @property
    def n_frames(self) -> int:
        return self.samples.shape[0]

    @property
    def duration(self) -> float:
        return self.n_frames / float(self.sample_rate)

    def mono(self) -> np.ndarray:
        return to_mono(self.samples)

    def copy_with(self, samples: np.ndarray, sample_rate: int | None = None) -> AudioBuffer:
        return AudioBuffer(
            samples=samples,
            sample_rate=sample_rate or self.sample_rate,
            source=self.source,
        )


def to_mono(samples: np.ndarray) -> np.ndarray:
    """Downmix to a 1-D float32 array."""
    if samples.ndim == 1:
        return samples.astype(np.float32, copy=False)
    return samples.mean(axis=1).astype(np.float32, copy=False)


def resample(samples: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """High-quality resample via soxr (VHQ band-limited sinc).

    Falls back to scipy's polyphase filter if soxr is somehow unavailable —
    slightly worse stopband rejection, but no extra dependency.
    """
    if orig_sr == target_sr:
        return samples.astype(np.float32, copy=False)
    try:
        import soxr

        return soxr.resample(samples, orig_sr, target_sr, quality="VHQ").astype(np.float32)
    except ImportError:  # pragma: no cover - soxr is a hard dep; belt and braces
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(orig_sr, target_sr)
        return resample_poly(
            samples, target_sr // divisor, orig_sr // divisor, axis=0
        ).astype(np.float32)


def _decode_with_ffmpeg(path: Path, sample_rate: int | None) -> tuple[np.ndarray, int]:
    """Decode any container to float32 PCM via a single ffmpeg pipe."""
    ffmpeg = require_ffmpeg()
    sr = sample_rate or 48_000
    cmd = [
        ffmpeg,
        "-nostdin",
        "-loglevel", "error",
        "-i", str(path),
        "-f", "f32le",
        "-acodec", "pcm_f32le",
        "-ar", str(sr),
        "-",
    ]
    log.debug("decoding via ffmpeg: %s", path.name)
    try:
        proc = subprocess.run(cmd, capture_output=True, check=True)
    except subprocess.CalledProcessError as exc:  # pragma: no cover - depends on input
        stderr = exc.stderr.decode("utf-8", "replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode {path}: {stderr}") from exc

    raw = np.frombuffer(proc.stdout, dtype=np.float32)
    if raw.size == 0:
        raise RuntimeError(f"No audio stream decoded from {path}")
    # ffmpeg emits interleaved frames; we asked for the source layout, so probe it.
    channels = _probe_channels(path)
    if channels > 1:
        usable = (raw.size // channels) * channels
        raw = raw[:usable].reshape(-1, channels)
    return np.ascontiguousarray(raw), sr


def _probe_channels(path: Path) -> int:
    ffprobe = require_ffmpeg().replace("ffmpeg", "ffprobe")
    try:
        out = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-select_streams", "a:0",
                "-show_entries", "stream=channels",
                "-of", "csv=p=0",
                str(path),
            ],
            capture_output=True, text=True, check=True, timeout=30,
        )
        return max(1, int(out.stdout.strip().splitlines()[0]))
    except (subprocess.SubprocessError, ValueError, IndexError, OSError):
        return 1


def load_audio(
    path: str | Path,
    sample_rate: int | None = None,
    mono: bool = False,
) -> AudioBuffer:
    """Load `path` into an :class:`AudioBuffer`.

    Args:
        path: Any file ffmpeg or libsndfile can read.
        sample_rate: Resample to this rate. ``None`` keeps the source rate.
        mono: Downmix to a single channel.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Audio file not found: {p}")

    if p.suffix.lower() in _NATIVE_SUFFIXES:
        samples, sr = sf.read(p, dtype="float32", always_2d=False)
    else:
        samples, sr = _decode_with_ffmpeg(p, sample_rate)

    if mono:
        samples = to_mono(samples)
    if sample_rate is not None and sr != sample_rate:
        samples = resample(samples, sr, sample_rate)
        sr = sample_rate

    log.debug("loaded %s: %.2fs @ %d Hz", p.name, samples.shape[0] / sr, sr)
    return AudioBuffer(samples=samples, sample_rate=sr, source=p)


def save_audio(
    path: str | Path,
    buffer: AudioBuffer | np.ndarray,
    sample_rate: int | None = None,
    subtype: str = "PCM_16",
) -> Path:
    """Write audio to disk. Non-WAV/FLAC targets are muxed through ffmpeg."""
    if isinstance(buffer, AudioBuffer):
        samples, sr = buffer.samples, buffer.sample_rate
    else:
        if sample_rate is None:
            raise ValueError("sample_rate is required when passing a raw array")
        samples, sr = buffer, sample_rate

    out = Path(path).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    samples = np.clip(samples, -1.0, 1.0).astype(np.float32)

    if out.suffix.lower() in _NATIVE_SUFFIXES:
        sf.write(out, samples, sr, subtype=subtype)
        return out

    # Encode through ffmpeg (m4a/mp3/...): write a temp WAV then transcode.
    tmp = out.with_suffix(".papagaio.tmp.wav")
    sf.write(tmp, samples, sr, subtype="PCM_24")
    try:
        subprocess.run(
            [require_ffmpeg(), "-nostdin", "-loglevel", "error", "-y",
             "-i", str(tmp), str(out)],
            check=True, capture_output=True,
        )
    finally:
        tmp.unlink(missing_ok=True)
    return out


def probe_duration(path: str | Path) -> float:
    """Duration in seconds without decoding the whole file."""
    p = Path(path).expanduser()
    if p.suffix.lower() in _NATIVE_SUFFIXES:
        info = sf.info(p)
        return float(info.duration)
    ffprobe = require_ffmpeg().replace("ffmpeg", "ffprobe")
    out = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", str(p)],
        capture_output=True, text=True, check=True, timeout=30,
    )
    return float(out.stdout.strip())
