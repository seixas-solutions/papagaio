# Papagaio

**Local-first AI speech refinement for macOS / Apple Silicon.**

Papagaio transcribes spoken audio, finds the flaws — filler words, stutters,
repetitions, dead air, rushed delivery — and renders a cleaned-up version that
still sounds like the same person in the same room. Everything runs on your
machine: no uploads, no API keys, no per-minute billing.

Built for Portuguese (pt-BR) and English, on Apple Silicon, with MLX.

> **Status: 0.1.0, alpha.** The ASR → detect → plan → render pipeline works end
> to end. Voice re-synthesis is not built yet — see [ROADMAP.md](ROADMAP.md).

---

## What it actually does

| Stage | What happens |
|---|---|
| **ASR** | `mlx-whisper` transcribes with word-level timestamps on the Metal GPU. |
| **Hygiene** | Whisper's DTW timestamps are made monotonic and non-overlapping — a 50 ms boundary error is the difference between a clean splice and a clipped consonant. |
| **Detection** | Rule-based passes find fillers, stutters, repetitions, false starts, over-long pauses, and fast bursts. Optionally arbitrated by a local LLM. |
| **Planning** | Detections become an `EditPlan`: padded, snapped to the quietest nearby instant, merged when too close together, clamped when too aggressive. |
| **Rendering** | Cuts are spliced with zero-crossing snapping and equal-power crossfades. Fast speech is slowed with WSOLA — pitch and timbre untouched. |
| **Sidecars** | Transcript, detection report and edit plan are written as JSON, plus a transcript remapped onto the *edited* timeline. |

---

## Install

Papagaio uses a Conda environment named `papagaio` (see `CLAUDE.md`).

```bash
conda create -n papagaio python=3.12 -y   # 3.11+ works; 3.14 is tested
conda install -n papagaio -c conda-forge ffmpeg -y

# Core + Apple Silicon acceleration
conda run -n papagaio pip install -e '.[mlx]'

# Development
conda run -n papagaio pip install -e '.[mlx,dev]'
```

Then check your machine:

```bash
conda run -n papagaio papagaio doctor
```

```
       Papagaio environment
┌────────────────┬────────────────┐
│ Platform       │ Darwin / arm64 │
│ Apple Silicon  │ yes            │
│ Unified memory │ 16.0 GB        │
│ mlx-whisper    │ yes            │
│ ffmpeg         │ yes            │
│ ASR backend    │ mlx-whisper    │
└────────────────┴────────────────┘
```

### On dependencies

The core install is deliberately small: **numpy, scipy, soundfile, soxr, typer,
rich, pydantic**. All the DSP — WSOLA, crossfading, VAD, resampling — is written
against numpy and scipy directly, so `librosa` (and with it `numba` and
`llvmlite`, the most fragile links in the Python audio stack) is *not* a core
dependency. It lives in the `[analysis]` extra for spectral work.

Media containers are handled by shelling out to `ffmpeg` rather than through
`ffmpeg-python`; it is fewer moving parts and better error messages.

---

## Use

```bash
# See what it would change, without touching audio
papagaio detect talk.m4a

# Refine it
papagaio process talk.m4a -o talk.clean.wav

# Plan the edit but write nothing
papagaio process talk.m4a --dry-run

# Portuguese, slow the rushed parts down too
papagaio process aula.mp4 -l pt --fix-pace -o aula.clean.wav

# Be less aggressive: only act on high-confidence detections
papagaio process talk.m4a --min-confidence 0.8 --keep-silences

# Transcript only
papagaio transcribe talk.m4a --text
```

`process` prints a table of what it found and a before/after summary, and writes
`talk.clean.transcript.json`, `.report.json`, `.plan.json` and `.edited.json`
next to the output (disable with `--no-sidecars`).

### As a library

```python
from papagaio import Pipeline, PapagaioConfig

config = PapagaioConfig()
config.asr.language = "pt"
config.detection.max_silence = 1.2

pipeline = Pipeline(config)
result = pipeline.run("talk.m4a", "talk.clean.wav")

print(result.summary())
# {'source_duration': 612.4, 'output_duration': 548.1, 'time_saved': 64.3, ...}
```

Every stage is separately callable, so you can inspect and edit a plan before
rendering it:

```python
audio      = pipeline.load("talk.m4a")
transcript = pipeline.transcribe(audio)
report     = pipeline.detect(transcript)

plan = pipeline.plan(report, audio)
plan.ops = [op for op in plan.ops if op.duration < 2.0]   # veto the big cuts

edited = pipeline.render(audio, plan)
```

---

## Configuration

Defaults are conservative on purpose: **butchering a good take is much worse
than leaving one "é" in place.** Override with a TOML file:

```toml
# papagaio.toml
[asr]
model = "mlx-community/whisper-large-v3-turbo"
language = "pt"

[detection]
max_silence = 1.2            # pauses longer than this get shortened
target_silence = 0.4         # ...down to this
keep_breath_padding = 0.08   # audio left on each side of a cut
extra_fillers = ["cara", "mano"]
protected_words = ["tipo"]   # never remove, whatever the detector says

[editing]
crossfade_ms = 20.0
max_stretch_factor = 1.5
```

```bash
papagaio process talk.m4a -c papagaio.toml
```

---

## Two problems worth knowing about

Papagaio's job is to delete parts of someone's speech. The two ways that goes
wrong are worth stating plainly, because the design is shaped around them.

**1. `é` is both Brazil's most common filler and the verb "to be".**
So fillers live in two tiers. *Hesitation*-tier entries are non-lexical sounds
("hmm", "uhh", "ãh") that exist in no dictionary — those are cut on sight.
*Discourse*-tier entries are real words used as tics ("tipo", "like", "sabe",
and `é`) — those need contextual evidence before anything happens: drawled
delivery, flanking pauses, comma-bracketing by the ASR, immediate repetition, or
low ASR confidence. `"Ele é bom"` survives; `"éééé, sei lá"` does not.

**2. Cross-language homographs.** English `um` is a filler; Portuguese `um`
means "a/one". Since the default language set is `["pt", "en"]`, every homograph
is confined to the discourse tier and a word protected by *either* language is
protected overall. Merging languages can never make one of them destructive.

The same instinct runs through the audio layer: cuts are padded so breaths
survive, snapped to the quietest nearby instant, and crossfaded with an
equal-power curve. Splices closer together than a crossfade are merged, because
two clicks 10 ms apart are worse than one slightly longer cut.

---

## Layout

```
papagaio/
├── papagaio/
│   ├── cli.py            # typer CLI: doctor, transcribe, detect, process
│   ├── pipeline.py       # orchestration; every stage separately callable
│   ├── config.py         # pydantic config, TOML-loadable
│   ├── types.py          # Word, Transcript, Disfluency, EditPlan
│   ├── asr/              # backends (mlx-whisper, faster-whisper) + alignment
│   ├── nlp/              # lexicons, fillers, repetitions, pacing, LLM review
│   ├── audio/            # VAD, edit planning, splicing, WSOLA
│   └── utils/            # audio IO, logging, device probing, timeline math
└── tests/                # 80 tests, no model downloads, no fixture audio
```

## Develop

```bash
conda run -n papagaio pytest
conda run -n papagaio ruff check papagaio tests
conda run -n papagaio mypy papagaio
```

The test suite is fully synthetic — generated tones, hand-built transcripts — so
it runs in well under a second and needs no models or audio files. The
highest-value tests are the negatives: the ones asserting Papagaio *doesn't*
delete "um tipo de café".

## License

MIT — see [LICENSE](LICENSE).
