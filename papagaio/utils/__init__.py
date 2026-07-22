"""Shared helpers: audio IO, logging, device probing, timeline math."""

from .audio_io import AudioBuffer, load_audio, probe_duration, resample, save_audio, to_mono
from .device import DeviceInfo, detect_device, ffmpeg_available, has_module, require_ffmpeg
from .logger import get_console, get_logger, setup_logging
from .timeline import TimelineMap, remap_transcript

__all__ = [
    "AudioBuffer",
    "load_audio",
    "save_audio",
    "to_mono",
    "resample",
    "probe_duration",
    "DeviceInfo",
    "detect_device",
    "has_module",
    "ffmpeg_available",
    "require_ffmpeg",
    "get_logger",
    "get_console",
    "setup_logging",
    "TimelineMap",
    "remap_transcript",
]
