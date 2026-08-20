# VoiceMate — Integrated End-to-End Voice AI Assistant Deployment (Local-First · Pure Python)

🌐 [中文](README.md) | **English**

VoiceMate consolidates the **complete voice-AI-assistant pipeline — from deployment to runtime — into a single repository**: one command downloads models, installs STT, clones a voice, and trains a wake word, then runs the "wake → transcribe → chat → synthesize → play" loop. Every speech component (wake word, ASR, TTS) runs locally; only the LLM conversation goes to a cloud API — **currently DeepSeek is the only supported backend**.

All code (setup, runtime, validation) is pure Python standard library with no third-party Python packages (microphone capture uses system ffmpeg, playback uses macOS `afplay`; TTS uses the CrispASR prebuilt binary + GGUF models, no Python dependency).

> **⚠️ Platform note: currently tested on macOS only** (Apple Silicon / M4 Pro, macOS 14+). This project depends on macOS system components (`afplay`, avfoundation microphone capture, CrispASR Metal acceleration) and Homebrew. Linux / Windows are untested and not guaranteed to work.

## Workflow

**Runtime loop** (`voice_assistant.py`):

```
Runtime loop of the voice assistant (voice_assistant.py)
────────────────────────────────────────────────────────────
Microphone ──▶ Wake word ──▶ Local ASR ──▶ DeepSeek chat ──▶ TTS synth ──▶ Speaker
(ffmpeg)     openWakeWord   whisper-server (cloud API)    CrispASR     (afplay)
16kHz PCM     entered on hit  zh transcript   text reply    CosyVoice3   24kHz WAV
                                                              │
                                                              ▼
                                        back to listening, waiting for next wake
────────────────────────────────────────────────────────────
```

**One-click deployment pipeline** (`setup_and_run.py`, every step idempotent — skipped when ready):

```
One-click deployment pipeline (setup_and_run.py)
────────────────────────────────────────────────────────────
① Download ──▶ ② Install STT ──▶ ③ Clone voice ──▶ ④ Train wake word ──▶ ⑤ Run app
CrispASR bin     whisper-server    MatrixStudio/      wakeword_          voice_
+ CosyVoice3     + whisper.cpp     TTS-SCDuFSC        pipeline.py        assistant.py
GGUF (GitHub/HF)  model (HF)       corpus (HF)        (record→train)
────────────────────────────────────────────────────────────
```

## Pipeline Overview

| Stage | Solution | Runs on | Notes |
| --- | --- | --- | --- |
| Wake word training | `wakeword_pipeline.py` (record → train → validate → re-record) | local | custom wake phrase |
| Wake word detection | openWakeWord (sidecar) | local | audio never leaves local memory before wake |
| Speech recognition ASR | whisper.cpp / whisper-server + ggml model | local | Chinese transcription |
| LLM conversation | DeepSeek (deepseek-chat) | cloud API | **currently DeepSeek only** |
| Speech synthesis TTS | CrispASR + CosyVoice3 GGUF | local (Metal) | Chinese TTS, cloned voice |
| Voice cloning | default corpus MatrixStudio/TTS-SCDuFSC | local | zero-shot voice profile |

## Components (5 scripts)

- `scripts/setup_and_run.py`: **entry point (one-click prepare + run)**. Automatically downloads TTS models (CrispASR binary + CosyVoice3 GGUF), installs STT (whisper-server + whisper.cpp model), clones a voice (default MatrixStudio/TTS-SCDuFSC), trains the wake word model, then launches the app; every step is idempotent and it runs `voice_assistant.py` directly when everything is ready. `--check` only reports readiness.
- `scripts/voice_assistant.py`: **app main program**. Reads `.env`, starts whisper-server (STT), the crispasr TTS server (CosyVoice3 GGUF), and the wake-word sidecar (built-in `--sidecar` subcommand; models read from the dedicated directory), running the "wake → ack → listen → DeepSeek → synthesize → play" loop.
- `scripts/wakeword_pipeline.py`: **full custom wake-word pipeline**. Data collection (record positive/negative clips with reading prompts) → train base model + verifier → validation (detection / false activation / boundary / silence) → guided re-recording loop until passing; training environment and models go to the dedicated `.cache/models/wakeword/` directory.
- `scripts/clone_tts_voice.py`: **voice cloning workflow**. Builds a reference audio + transcript from a HuggingFace corpus (default [MatrixStudio/TTS-SCDuFSC](https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC), via the datasets-server HTTP API, no third-party packages) or from a local reference WAV, then registers and activates a CosyVoice voice profile (with validation, transcoding, delete/list).
- `scripts/benchmark_cosyvoice_gguf.py`: **CosyVoice GGUF latency benchmark** (RTF metric, Metal accelerated).

## Requirements

- Platform: **macOS only** (currently tested on Apple Silicon / M4 Pro, macOS 14+; depends on macOS `afplay`, avfoundation capture and Metal acceleration; Linux / Windows untested).
- Python 3.10+ (main program; openWakeWord packaging requires system CPython 3.12, see docs/WAKE_WORD.md; TTS is a prebuilt binary with no Python requirement).
- ffmpeg (microphone capture, `brew install ffmpeg`).
- Homebrew needed only for first-time automatic install (to install the `whisper-cpp` formula providing whisper-server; not needed if a whisper-server binary already exists).
- Chat backend: DeepSeek API (requires a platform API key).

## Install & Setup (one command)

```bash
# 1. Create .env and fill in the DeepSeek API key
cp .env.example .env
# Edit .env: DEEPSEEK_API_KEY=sk-...

# 2. One-click prepare + run: auto-download TTS models → install STT → clone voice
#    (default corpus) → train wake word (record your wake phrase) → launch the app
python3 scripts/setup_and_run.py

# Other common usage
python3 scripts/setup_and_run.py --check          # only report readiness
python3 scripts/setup_and_run.py --no-run         # prepare only, don't launch
python3 scripts/setup_and_run.py --wake-phrase 小澜 --force-wakeword   # custom phrase + force retrain
```

The first time ffmpeg captures the microphone, macOS will show a microphone permission prompt — please allow it. Say your wake word to wake the assistant, then wait for the spoken reply. Wake-word training is interactive (recording / re-recording); once everything is ready, running `python3 scripts/setup_and_run.py` again launches the app directly.

## Model Directories (auto-downloaded by setup_and_run.py; restart takes effect after replacement)

TTS and wake-word models live in dedicated directories: `setup_and_run.py` automatically downloads/verifies missing parts (CrispASR binary from GitHub releases; GGUF and whisper.cpp models from HuggingFace, all with size checks). You may also place/replace files manually — replacing a file takes effect after restart:

```
.cache/models/
  tts/                         # TTS (CosyVoice3 GGUF + CrispASR binary)
    bin/crispasr-macos/crispasr
    cstr-cosyvoice3-0.5b-2512-GGUF/{llm-q4_k,flow-q8_0,hift-f16,s3tok-f16,campplus-f16,voices}.gguf
    voices/                    # voice profiles (active.json + profiles/<id>/{prompt.wav,prompt.txt,profile.json})
  wakeword/                    # wake word (trained by wakeword_pipeline.py or placed manually)
    wakeword_model.onnx        # wake-word base model (.onnx or .tflite)
    melspectrogram.onnx        # feature model (same extension as the wake-word model)
    embedding_model.onnx
    silero_vad.onnx
    verifier.pkl               # optional: second-pass verifier
```

Model completeness is checked at app startup (fail closed — it tells you exactly what is missing); replacing a file takes effect after restart.

## TTS Implementation & Benchmark

Speech synthesis uses the community GGUF conversion ([`cstr/cosyvoice3-0.5b-2512-GGUF`](https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF)) with the [CrispASR](https://github.com/CrispStrobe/CrispASR) prebuilt binary (llama.cpp family, Metal/GPU on macOS). Models are preloaded during initialization (server startup); afterwards each request only pays synthesis cost. Measured locally (Apple M4 Pro):

| Combination | Model preload | Median latency | RTF | Faster than realtime |
| --- | --- | --- | --- | --- |
| `llm-q4_k + flow-q8_0` (745 MB, default) | 9.1s | 1.32s | 0.34 | 2.9× |
| `llm-rl-q4_k + flow-q8_0` (RL talker) | 9.1s | 1.18s | 0.35 | 2.8× |
| `llm-f16 + flow-f16` (full reference) | 10.2s | 1.26s | 0.41 | 2.4× |
| my-voice cloned voice (`llm-q4_k + flow-q8_0`) | 9.1s | 1.10s | 0.37 | 2.7× |

RTF = synthesis time ÷ audio duration; ≤ 1 means faster than realtime. After changing models/voices, re-run `scripts/benchmark_cosyvoice_gguf.py --rounds 5` (exit code 1 when median RTF exceeds the threshold). See "延迟基准与模型选型" (Latency benchmark & model selection) in `docs/COSYVOICE.md`.

## Voice Cloning

Cloning a voice adds a managed profile to the dedicated directory (`.cache/models/tts/voices/profiles/<id>/` containing `prompt.wav` + `prompt.txt` + `profile.json`, with `voices/active.json` pointing to it). Reference audio should be 3–30 seconds, ≥16 kHz, with clear content; the transcript must match the audio verbatim.

`scripts/clone_tts_voice.py` clones and activates in one step:

```bash
# Clone and activate from a HuggingFace corpus (default: MatrixStudio/TTS-SCDuFSC)
python3 scripts/clone_tts_voice.py --consent
# Or use a local reference WAV (transcript is read from stdin)
python3 scripts/clone_tts_voice.py --reference-wav /abs/prompt.wav --prompt-text - --voice-id my-voice --consent < prompt.txt

python3 scripts/clone_tts_voice.py --list                          # list existing profiles
python3 scripts/clone_tts_voice.py --delete --voice-id <id> --consent  # delete a profile
```

Corpus mode paginates rows through the datasets-server HTTP API and downloads only a few candidate clips, automatically picking a sample that meets the duration / sample-rate / transcript requirements, transcodes it to 16 kHz mono PCM, and registers it. Restart `python3 scripts/voice_assistant.py` for it to take effect; see `docs/COSYVOICE.md` for details.

> Note: the default corpus [MatrixStudio/TTS-SCDuFSC](https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC) is licensed **CC BY-NC-ND 4.0** (non-commercial, no derivatives). Please use cloned voices only for personal / non-commercial purposes and follow the corpus card's terms of use.

## Acknowledgments (Related Projects)

This project is an integration and orchestration layer built on these excellent open-source projects/services — special thanks to their authors and communities:

| Project | Role in this project | License | Link |
| --- | --- | --- | --- |
| openWakeWord | Wake word engine (sidecar, local) | Apache-2.0 | https://github.com/dscripka/openWakeWord |
| whisper.cpp | Local speech recognition (whisper-server + ggml model) | MIT | https://github.com/ggml-org/whisper.cpp |
| DeepSeek | LLM chat API (the only LLM backend of this project) | platform service | https://platform.deepseek.com/ |
| CrispASR | TTS inference engine (prebuilt binary, Metal accelerated) | MIT | https://github.com/CrispStrobe/CrispASR |
| cstr/cosyvoice3-0.5b-2512-GGUF | CosyVoice3 GGUF conversion (Chinese/multilingual TTS) | Apache-2.0 | https://huggingface.co/cstr/cosyvoice3-0.5b-2512-GGUF |
| FunAudioLLM/Fun-CosyVoice3-0.5B-2512 | Upstream original CosyVoice3 model | Apache-2.0 | https://huggingface.co/FunAudioLLM/Fun-CosyVoice3-0.5B-2512 |
| MatrixStudio/TTS-SCDuFSC | Default voice-cloning corpus | CC BY-NC-ND 4.0 | https://huggingface.co/datasets/MatrixStudio/TTS-SCDuFSC |
| ffmpeg / afplay | Microphone capture / audio playback (system tools) | LGPL/GPL / system | https://ffmpeg.org/ |

Copyrights and licenses of the models, binaries and corpora belong to their respective projects; this project only downloads, verifies and orchestrates them.

## Security & Privacy

- Before wake-up, PCM audio only enters the openWakeWord sidecar in local memory — never written to disk, never logged, never sent out; it never reaches Whisper/LLM before the wake word is hit.
- Conversations, transcripts and model settings are not persisted by this project.
- The TTS server only listens on the `127.0.0.1` loopback address (crispasr `--host 127.0.0.1`), never on the LAN.
- `DEEPSEEK_API_KEY` is only read from `.env` (`.env` is gitignored) and never appears in any log.

## Buy me a coffee ☕

If this project helps you, feel free to buy the author a coffee to support ongoing maintenance:

[![Buy me a coffee](https://img.shields.io/badge/Buy%20me%20a%20coffee-Buy%20me%20a%20coffee-FF813F?style=flat-square&logo=buymeacoffee&logoColor=white)](https://couchette.github.io/donate/)

## License

This project is released under the [BSD 2-Clause "Simplified" License](LICENSE).
