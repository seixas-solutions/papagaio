"""Audio editing: cut planning, artifact-free splicing, time-stretching."""

from .editor import crossfade_concat, render_plan, snap_to_zero_crossing
from .planner import build_edit_plan
from .timestretch import time_stretch, wsola
from .vad import EnergyProfile, compute_energy_profile, find_silences, nearest_quiet_point

__all__ = [
    "build_edit_plan",
    "render_plan",
    "crossfade_concat",
    "snap_to_zero_crossing",
    "time_stretch",
    "wsola",
    "compute_energy_profile",
    "find_silences",
    "nearest_quiet_point",
    "EnergyProfile",
]
