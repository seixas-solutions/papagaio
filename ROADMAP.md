# Papagaio — Roadmap

The through-line: **every phase must make the output sound more like the speaker
meant to say it, and never less like the speaker.** A feature that improves the
transcript but degrades the voice is a regression.

Ordering is by dependency and by risk. Phases 1–2 are the foundation and are
built; phase 3 makes it trustworthy on real recordings; phase 4 is the ambitious
one and is deliberately last, because it is the only stage that *fabricates*
audio rather than rearranging it.

---

## Phase 1 — Foundation ✅ *shipped in 0.1.0*

The full analyze → edit → render loop, end to end.

- [x] Modular package layout (`asr` / `nlp` / `audio` / `utils`), lazy backend imports
- [x] `mlx-whisper` backend with word-level timestamps; `faster-whisper` fallback
- [x] Timestamp hygiene: monotonic, non-overlapping, duration-clamped alignment
- [x] Filler detection with a two-tier lexicon (hesitation vs. discourse), pt-BR + en
- [x] Stutter, repetition and false-start detection
- [x] Long-pause detection with trim-to-target (never trim-to-zero)
- [x] Fast-speech detection via syllable-rate estimation
- [x] `EditPlan` as the single contract between analysis and audio
- [x] Cut planning: breath padding, silence snapping, adjacent-cut merging
- [x] Artifact-free splicing: zero-crossing snapping + equal-power crossfades
- [x] WSOLA time-stretching, pitch- and timbre-preserving, stereo-coherent
- [x] Timeline remapping so the transcript matches the *edited* audio
- [x] `typer` CLI: `doctor`, `transcribe`, `detect`, `process`, with `--dry-run`
- [x] TOML configuration; JSON sidecars for transcript, report and plan
- [x] 79 synthetic tests, sub-second, no model downloads

## Phase 2 — Detection quality 🔨 *next*

Rules get you 80% and then stop. This phase is about the tail.

- [ ] **Validate against real recordings.** Assemble a small pt-BR corpus with
      hand-annotated disfluencies; measure precision/recall per kind. Precision
      matters far more than recall here — publish both.
- [ ] **Prosodic filler detection.** Fillers are flat in pitch and abnormally
      long. F0 contour + duration should catch elongated hesitations the lexicon
      misses entirely, including ones Whisper transcribes as a real word.
- [ ] **Breath and mouth-click detection.** Currently invisible to the pipeline;
      they are among the most noticeable things a listener wants gone.
- [ ] **Non-speech events.** Coughs, chair scrapes, keyboard noise.
- [ ] Tune the LLM reviewer: prompt iteration, few-shot examples, and a
      measurement of whether it actually beats the rules (it may not).
- [ ] Speaker diarization, so multi-speaker recordings don't get one speaker's
      pacing rules applied to another's.
- [ ] Per-speaker filler profiling — everyone's tic is different; learn it from
      the first few minutes rather than assuming a fixed lexicon.

## Phase 3 — Editing quality & trust

Making it safe to point at a recording that matters.

- [ ] **Interactive review UI.** A waveform with proposed cuts, each individually
      auditionable and vetoable. The single highest-value feature in this file:
      it converts "hope the detector was right" into "I checked".
- [ ] **A/B preview rendering** — original vs. edited for a single cut, instantly.
- [ ] EDL / OTIO export so the plan can go into Resolve, Premiere or Audacity
      instead of being rendered here.
- [ ] Video support: apply the same plan to the video track, keeping A/V sync.
- [ ] Room-tone synthesis to fill trimmed pauses, so silence matches the room
      instead of going digitally dead.
- [ ] Adaptive crossfade width based on local spectral content — a plosive needs
      a different splice than a sustained vowel.
- [ ] Loudness normalization (EBU R128) as an output stage.
- [ ] Batch mode with progress and resumability for long recordings.
- [ ] Whisper-alignment caching, so re-running with different detection settings
      doesn't re-transcribe.

## Phase 4 — Re-synthesis (the hard one)

Replacing ruined words with generated audio in the speaker's own voice. This is
last for a reason: it is the only stage that can produce a recording of someone
saying something they didn't say.

- [ ] Zero-shot voice cloning on MLX (XTTS-v2 / F5-TTS class models)
- [ ] Splice synthesized words into real audio with prosody matching — the hard
      part is not the synthesis, it is making the seam inaudible
- [ ] Use `LOW_CONFIDENCE` detections (already produced, currently advisory) as
      the candidate set for repair
- [ ] Explicit, non-optional guardrails: every re-synthesized span logged in the
      sidecar, marked in the UI, and disabled unless explicitly requested. A tool
      that quietly puts words in someone's mouth is not one worth shipping.

## Phase 5 — Reach

- [ ] Additional languages: es, fr, it (the lexicon architecture already supports
      it; each needs a native speaker's judgment on the discourse tier)
- [ ] Real-time / streaming mode
- [ ] Whisper.cpp backend for non-Apple platforms
- [ ] Python API documentation site
- [ ] Homebrew formula

---

## Non-goals

Worth stating, so scope stays honest:

- **Music editing.** WSOLA is chosen precisely because it is excellent on speech
  and poor on polyphonic material. Papagaio is not a DAW.
- **Cloud processing.** Local-first is the point. No upload path will be added.
- **Fully automatic, unreviewed publishing.** Papagaio proposes an edit. A human
  approves it. `--dry-run` and the review UI exist to keep it that way.
- **Content rewriting.** It removes what the speaker didn't mean to say. It does
  not change what they did.
