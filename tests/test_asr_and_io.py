"""ASR adapters, timestamp hygiene, config loading and audio IO round-trips."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import SAMPLE_RATE, make_transcript, make_words

from papagaio.asr import get_backend
from papagaio.asr.aligner import sanitize_timestamps, word_gaps
from papagaio.asr.base import normalize_whisper_result
from papagaio.config import ASRConfig, PapagaioConfig
from papagaio.types import Transcript
from papagaio.utils.audio_io import AudioBuffer, load_audio, save_audio, to_mono

# --- Whisper adapter ----------------------------------------------------------


def test_normalize_whisper_result():
    raw = {
        "language": "pt",
        "segments": [
            {
                "start": 0.0,
                "end": 1.0,
                "text": " Olá mundo",
                "words": [
                    {"word": " Olá", "start": 0.0, "end": 0.4, "probability": 0.9},
                    {"word": " mundo", "start": 0.5, "end": 1.0, "probability": 0.8},
                ],
            }
        ],
    }
    t = normalize_whisper_result(raw, model="test", duration=1.0)
    assert t.language == "pt"
    assert [w.text.strip() for w in t.words] == ["Olá", "mundo"]
    assert t.words[0].probability == pytest.approx(0.9)


def test_missing_word_timestamps_are_synthesized_with_low_confidence():
    """Segments without word timings must still yield usable, flagged words."""
    raw = {"segments": [{"start": 0.0, "end": 2.0, "text": "um dois três", "words": []}]}
    t = normalize_whisper_result(raw, model="test", duration=2.0)
    assert len(t.words) == 3
    assert t.words[0].start == pytest.approx(0.0)
    assert t.words[-1].end == pytest.approx(2.0, abs=0.01)
    # Synthetic alignment is untrustworthy and must say so.
    assert all(w.probability <= 0.5 for w in t.words)


def test_transcript_json_round_trip():
    t = make_transcript(make_words([("um", 0.0, 0.5), ("dois", 0.6, 1.0)]), duration=1.0)
    back = Transcript.from_dict(t.to_dict())
    assert [w.text for w in back.words] == [w.text for w in t.words]
    assert back.language == t.language


# --- Timestamp hygiene --------------------------------------------------------


def test_sanitize_fixes_overlaps():
    words = make_words([("um", 0.0, 0.6), ("dois", 0.4, 1.0)])
    sanitize_timestamps(make_transcript(words))
    assert words[0].end <= words[1].start


def test_sanitize_fixes_reversed_spans():
    words = make_words([("um", 0.8, 0.2)])
    sanitize_timestamps(make_transcript(words))
    assert words[0].start < words[0].end


def test_sanitize_clamps_runaway_word_durations():
    """A 30 s 'word' is an alignment failure; left alone it would eat real speech."""
    words = make_words([("um", 0.0, 30.0)])
    sanitize_timestamps(make_transcript(words), max_word_duration=3.0)
    assert words[0].duration == pytest.approx(3.0)


def test_word_gaps():
    words = make_words([("um", 0.0, 0.5), ("dois", 1.0, 1.5), ("três", 1.5, 2.0)])
    gaps = word_gaps(words)
    assert len(gaps) == 1
    assert gaps[0][:2] == pytest.approx((0.5, 1.0))


# --- Backends -----------------------------------------------------------------


def test_unknown_backend_rejected():
    with pytest.raises(ValueError, match="Unknown ASR backend"):
        get_backend(ASRConfig(backend="not-a-backend"))


def test_backend_resolution_never_raises_unexpectedly():
    """Either a backend is available, or we get a clear, actionable RuntimeError."""
    try:
        backend = get_backend(ASRConfig())
        assert backend.is_available()
    except RuntimeError as exc:
        assert "papagaio doctor" in str(exc)


# --- Config -------------------------------------------------------------------


def test_defaults_are_conservative():
    cfg = PapagaioConfig()
    assert cfg.detection.remove_fillers is True
    assert cfg.detection.fix_fast_speech is False  # opt-in: stretching is lossy
    assert cfg.editing.crossfade_ms > 0


def test_config_loads_from_toml(tmp_path):
    path = tmp_path / "papagaio.toml"
    path.write_text(
        "[asr]\nlanguage = 'pt'\nmodel = 'custom/model'\n\n"
        "[detection]\nmax_silence = 1.5\n",
        encoding="utf-8",
    )
    cfg = PapagaioConfig.load(path)
    assert cfg.asr.language == "pt"
    assert cfg.asr.model == "custom/model"
    assert cfg.detection.max_silence == pytest.approx(1.5)
    assert cfg.detection.target_silence == pytest.approx(0.35)  # untouched default


def test_config_accepts_a_tool_papagaio_table(tmp_path):
    path = tmp_path / "pyproject.toml"
    path.write_text("[tool.papagaio.asr]\nlanguage = 'en'\n", encoding="utf-8")
    assert PapagaioConfig.load(path).asr.language == "en"


def test_missing_config_raises():
    with pytest.raises(FileNotFoundError):
        PapagaioConfig.load("/nonexistent/papagaio.toml")


# --- Audio IO -----------------------------------------------------------------


def test_wav_round_trip(tmp_path, tone):
    path = tmp_path / "out.wav"
    save_audio(path, tone, subtype="FLOAT")
    back = load_audio(path)
    assert back.sample_rate == tone.sample_rate
    assert back.n_frames == tone.n_frames
    assert np.allclose(back.samples, tone.samples, atol=1e-5)


def test_load_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        load_audio("/nonexistent/audio.wav")


def test_to_mono_downmixes():
    stereo = np.stack([np.ones(100), np.zeros(100)], axis=1).astype(np.float32)
    mono = to_mono(stereo)
    assert mono.ndim == 1
    assert np.allclose(mono, 0.5)


def test_audio_buffer_properties():
    buf = AudioBuffer(samples=np.zeros(SAMPLE_RATE, dtype=np.float32), sample_rate=SAMPLE_RATE)
    assert buf.duration == pytest.approx(1.0)
    assert buf.channels == 1
