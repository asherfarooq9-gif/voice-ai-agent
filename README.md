# voice-agent

A voice AI agent skeleton: **audio in → voice-activity detection → speech-to-text → LLM with tool calling → text-to-speech → audio out**, as a FastAPI WebSocket service plus a CLI that works on WAV files. The use case is booking appointments against a SQLite calendar.

It is built around the parts of a voice agent that are hard in practice (endpointing, barge-in, turn-taking, latency, hostile input, privacy, prompt injection) and it runs **fully offline** with deterministic fake providers.

## Status (read this first)

| | |
|---|---|
| **Ran here** | 237 pytest tests pass (VAD, endpointing, state machine, barge-in races, calendar/DST, tools, hostile WebSocket input, Twilio signatures, CLI). `ruff`, `mypy --strict`, `bandit`, `pip-audit` clean. `voice-agent demo` and a live `uvicorn` + `websockets` client smoke run succeeded. |
| **Not run here** | Every real provider (Anthropic, OpenAI, faster-whisper, OpenAI TTS): no API keys or model downloads in the build sandbox. They are written against the SDKs and **untested**. Live Twilio traffic. Real microphones and phone lines. `docker build` (no Docker daemon in the sandbox). |
| **Not real data** | All audio is synthetic: pure tones, silence and noise generated in code. The fake STT does not understand speech; it maps a tone frequency to a canned transcript. No real voices or recordings of people are used. |
| **Latency numbers** | Anything labelled `SIMULATED` is the configured delay of a fake provider on a virtual clock. It says nothing about real-world latency. No real latency has been measured. |
| **To get real results you must** | set API keys, pick real providers in `.env`, connect a real audio client with echo cancellation, and measure latency yourself (the tracker switches to a monotonic wall clock automatically and drops the `SIMULATED` label). |

## Architecture

```mermaid
flowchart LR
  C[Client mic/speaker] -- "16 kHz PCM frames" --> WS[/ws/voice/]
  WS --> L[Limits: size, rate, idle, origin, auth]
  L --> V[Endpointer: energy+ZCR VAD]
  V -- utterance --> S[STT]
  S --> M[(Memory: token budget)]
  M --> LLM[LLM + tools]
  LLM <--> T[Tools: availability, propose, confirm]
  T <--> DB[(SQLite calendar, UTC)]
  LLM --> TTS[TTS stream]
  TTS -- "PCM chunks" --> WS
  V -. "speech while agent talks" .-> B{Barge-in}
  B -. "cancel turn task" .-> LLM
  B -. "cancel turn task" .-> TTS
  SM[Turn state machine] --- V
  SM --- B
```

States: `idle → listening → thinking → speaking → idle`, with `interrupted` as the transient state while a barge-in cancels in-flight work (`speaking|thinking → interrupted → listening`). Every one of the 5×8 state/event pairs is tested.

## Quickstart (offline, no keys)

```bash
uv venv .venv && uv pip install -p .venv -r requirements-dev.txt && uv pip install -p .venv --no-deps -e .
.venv/bin/voice-agent demo                       # scripted booking conversation, fake providers
.venv/bin/voice-agent fixture book in.wav        # synthetic tone WAV the fake STT maps to a transcript
.venv/bin/voice-agent run in.wav --out reply.wav # WAV in, reply WAV out
.venv/bin/voice-agent serve                      # ws://127.0.0.1:8000/ws/voice (loopback only)
```

Real output of `voice-agent demo` (fake providers; the date is computed 7 days ahead):

```
caller: hello there
agent : Hello! I can help you book an appointment.
caller: hi I'd like to book a cleaning for thirty minutes my name is Sam
agent : I can book Cleaning for Sam on Monday December 28 at 10:00 AM EST. Shall I confirm that?
caller: yes please
agent : You're all booked for Monday December 28 at 10:00 AM EST. Goodbye.
latency (last turn): {"stt": 150.0, "llm_first_token": 300.0, "tts_first_byte": 100.0}
  -> SIMULATED: virtual clock + fake providers; not a real-world measurement
```

## WebSocket protocol

1. Client sends JSON `{"type":"start","sample_rate":16000,"encoding":"pcm_s16le","token":"..."}` within 5 s. Server answers `{"type":"ready"}`.
2. Client streams binary frames of 16 kHz mono signed 16-bit little-endian PCM (even length, 160 B to 16 KiB each; 20 ms = 640 B is typical).
3. Server sends JSON events (`state`, `transcript`, `agent_text`, `interrupt`, `latency`, `error`) and binary PCM frames of agent speech. **On `interrupt` the client must discard queued playback.** The client must do acoustic echo cancellation, otherwise the agent hears itself and barges in on itself.
4. `{"type":"stop"}` flushes the open utterance, lets the reply finish (10 s cap) and closes.

Close codes: 1003 wrong format, 1008 policy (auth, flood, protocol errors, bad origin), 1009 too big, 1013 server full, 1001 idle/session limit.

## Configuration (`VOICE_*` env vars, see `.env.example`)

| Variable | Default | Meaning |
|---|---|---|
| `VOICE_STT_PROVIDER` / `LLM_PROVIDER` / `TTS_PROVIDER` | `fake` | `fake`, or `faster_whisper`\|`openai` (STT), `anthropic`\|`openai` (LLM), `openai` (TTS). Real ones are untested. |
| `VOICE_LLM_MODEL` | – | Required for a real LLM. Startup fails loudly if missing. |
| `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` | – | Required by the matching real provider. |
| `VOICE_WS_AUTH_TOKEN` | empty | Shared secret in the start message. **Required (startup fails) when any real provider is enabled**; `serve` also refuses a non-loopback bind without it. |
| `VOICE_STAGE_TIMEOUT_S`, `VOICE_MAX_BOOKINGS_PER_SESSION` | 20, 2 | Timeout for the STT and LLM stages; booking cap per call. |
| `VOICE_WS_ALLOWED_ORIGINS` | `[]` | JSON list of allowed browser origins; browsers are rejected otherwise. |
| `VOICE_MAX_SESSIONS`, `MAX_FRAME_BYTES`, `MAX_BYTES_PER_SECOND`, `MAX_MSGS_PER_SECOND`, `IDLE_TIMEOUT_S`, `MAX_SESSION_S`, `MAX_LISTEN_WALL_S`, `MAX_PROTOCOL_ERRORS` | 8, 16384, 96000, 200, 30, 600, 30, 5 | Abuse limits. |
| `VOICE_MEMORY_TOKEN_BUDGET` | 2000 | Hard cap (estimated tokens) on prompt + history; validated against the system prompt size. |
| `VOICE_DB_PATH`, `BUSINESS_TZ`, `OPEN_HOUR`, `CLOSE_HOUR` | `calendar.db`, `America/New_York`, 9, 17 | Calendar. |
| `VOICE_LOG_TRANSCRIPTS` | `false` | Keep false: transcripts are personal data. |
| `TWILIO_AUTH_TOKEN`, `VOICE_PUBLIC_BASE_URL` | empty | Enable `POST /twilio/voice` signature verification (otherwise 503). |

## VAD and endpointing

Hand-written energy + zero-crossing-rate detector on 20 ms frames (thresholds documented in `src/voice_agent/vad.py`): speech = RMS ≥ −40 dBFS and ZCR ≤ 0.35; 120 ms of speech starts an utterance, 600 ms of silence ends it, 15 s force-ends it. These are untuned defaults checked only on synthetic signals. Real speech (fricatives, breath noise, background music) will need tuning or a model-based VAD (`webrtcvad`/Silero were not installed or evaluated).

## Measured results (what was actually measured)

- Tests: `237 passed` in about 4 s (5 repeated runs under coverage all green). Line coverage `92%` overall; `97%` excluding `providers/real.py` (43%, untestable offline except its pure helpers).
- VAD CPU cost on this sandbox (single run, pure Python, 10 s of synthetic audio): 9–15 ms, about 0.1% of one core for real-time audio. Indicative only.
- No accuracy, WER or real latency figures exist, by design.

## Safety and privacy

- Caller speech is untrusted: delimited as data in the prompt, forged closing tags neutralised, tool allow-list, strict argument validation.
- Booking needs two steps. `confirm_booking` is refused in code unless the proposal was made in the immediately preceding turn, its read-back finished playing, and the caller's utterance is a short yes made only of yes/filler words. At most 2 bookings per call. A manipulated model cannot book on its own (tested).
- Logs carry lengths and ids, not transcripts; a logging filter also scrubs phone numbers and e-mails with linear scans (no regex backtracking). The calendar stores a first-name label in plain text.
- All SQL is parameterised. Timezones are validated; nonexistent (spring-forward) and ambiguous (fall-back) local times are rejected.

## Develop

```bash
.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/mypy
.venv/bin/pytest --cov=voice_agent
.venv/bin/bandit -r src && .venv/bin/pip-audit -r requirements.txt
```

## Limitations

- Fake STT/LLM/TTS only prove the plumbing; real quality, accuracy and latency are unknown.
- Utterances over 15 s are cut and the next segment barges in on the first (long monologues lose context).
- Barge-in sensitivity is a fixed 120 ms threshold; no echo cancellation or noise suppression server-side.
- Twilio: only webhook signature verification exists; Media Streams (mu-law 8 kHz) are not bridged. Signatures have no replay protection (Twilio does not provide one).
- "Yes" detection is a strict heuristic in English only. The token estimate is `chars/4`, not a tokenizer.
- Unauthenticated handshakes are counted separately from live sessions, but per-IP connection limits must come from a reverse proxy. TTS playback has no overall timeout.
- Single process, in-memory sessions, one SQLite file. No TLS (terminate it in a proxy), no per-user auth beyond a shared token.
- Docker image/compose were written but **not built** (no daemon here); the base image is digest-pinned and CI actions are SHA-pinned.

## What I would do next

Measure real latency with real providers and report percentiles; evaluate VAD on real recorded (consented) audio and add a model-based VAD; add Twilio Media Streams with mu-law transcoding; stream LLM tokens into TTS sentence by sentence; add reminders/cancellation tools; per-tenant auth and metrics.
