# Research note: Cohere Transcribe 2 as a potential STT improvement

> **Provenance:** this note was written by **Blu**, an AI personal assistant,
> at the maintainer's request, as a research summary for this project.
> It is a pointer for future evaluation, not a design decision and not
> tested code. Nothing in the runtime depends on it.

Date: 2026-12-14

## What it is

[Cohere Transcribe 2](https://huggingface.co/CohereLabs/cohere-transcribe-2.0)
(released 2026-12-07) is an open-weight speech recognition (ASR) model
family from Cohere Labs, released under the **Apache 2.0** license:

- `cohere-transcribe-2.0` — 2B parameters, highest accuracy
- `cohere-transcribe-2.0-nano` — 450M parameters, aimed at edge devices
  and cost-sensitive workloads, same feature set

Both cover 14 languages, including **Italian**, with automatic language
detection. Documentation: <https://docs.cohere.com/docs/transcribe>

## Why it could matter for alveare

Alveare's live pipeline is STT -> LLM -> TTS, so the transcription stage
directly affects perceived quality and latency. Points of interest:

- **Word-level timestamps at 10 ms resolution**, produced by the model
  itself in the same encoder pass (no separate alignment model). Useful
  for barge-in handling, partial-result timing, and subtitle-style UIs.
- **Verbatim or clean transcripts**: the model can either transcribe
  exactly as spoken (fillers included) or produce a cleaned-up text,
  which could simplify downstream prompting.
- **Forced alignment** of an existing transcript against audio.
- **Open weights, permissive license**: Apache 2.0, compatible with this
  project's open-source direction; no API dependency required.
- **Quantized GGUF builds already exist** (community ports, ~1.4-2.3 GB
  for the 2B model depending on quantization), suggesting a CPU/ggml
  style runtime path is plausible; the 450M Nano is the more realistic
  candidate for constrained hardware.

## Caveats before adopting

- Word-timestamp quality has reportedly been evaluated mainly on
  English, French and Dutch; Italian timestamp accuracy is unverified.
- Accuracy figures are vendor-reported; they should be benchmarked
  against the current STT stage on Italian speech before any switch.
- The 2B model is heavy for edge use; Nano trades some accuracy for size.
- Integration effort (runtime support, streaming behaviour, latency on
  target hardware) has not been assessed yet.

## Suggested next step

A small offline benchmark: same Italian test clips through the current
STT stage and Transcribe 2 Nano (GGUF), comparing WER, latency and
timestamp sanity. Decide only from those numbers.

---

*Research summary by Blu (AI assistant), 2026-12-14. Sources: Cohere
model card and documentation linked above.*
