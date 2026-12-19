# Interview notes

## Ten likely questions

1. **How does the agent know when the caller has finished speaking?** `vad.Endpointer` classifies 20 ms frames (RMS ≥ −40 dBFS and zero-crossing rate ≤ 0.35), needs 6 consecutive speech frames to start and 30 non-speech frames (600 ms) to end; 15 s force-ends. Trade-off: shorter silence feels faster but cuts people off.
2. **How does barge-in work, and what races did you consider?** Speech while `speaking` or `thinking` cancels the single per-turn task and awaits it, sends `interrupt` (client flushes playback), then goes `interrupted → listening`. Races tested: barge-in while TTS is blocked, while the socket send is blocked, while the LLM is thinking, right after TTS finished, and 25 rapid repeats with no leaked tasks.
3. **Why a state machine?** To make illegal sequences loud. The table in `state.py` is exhaustively tested for all state/event pairs and for reachability.
4. **What does the latency report mean?** STT, LLM first token and TTS first byte per turn. With fakes it is the configured fake delay on a virtual clock and is labelled SIMULATED. It is not a measurement of any real system.
5. **How do you stop prompt injection from booking things?** The prompt marks `<caller_speech>` as data, but the real control is code: tool allow-list and schema checks, and a confirm step requiring an earlier proposal, a heard read-back and a strict yes. A test scripts a "manipulated" model that confirms immediately and shows nothing is written.
6. **How do you handle DST?** Store UTC; parse local time with `zoneinfo`; round-trip to detect nonexistent times; compare fold offsets to detect ambiguous ones; reject both. Business hours are built from local wall-clock midnights. Tests cover 2026-03-08 and 2026-11-01 in New York.
7. **How are double bookings prevented?** Overlap query on half-open intervals inside `BEGIN IMMEDIATE`, under a lock, parameterised SQL only.
8. **What hostile WebSocket input is covered?** Oversized frames/text (1009), wrong format (1003), odd/tiny frames, random binary, message and byte floods (1008), idle and slow-drip, bad auth, bad Origin, session cap, accept failures not leaking slots.
9. **What would break in production?** Real VAD quality, echo (agent hearing itself), real provider latency and errors, long monologues (>15 s), no TLS/auth beyond a shared token, single process. I have not run real providers.
10. **How is PII handled?** Transcripts and phone numbers are not logged by default (lengths only); a linear-time scrubber catches leaks; the DB stores a first-name label only; tool crash tracebacks are not logged.

## Five things to understand before listing this on a CV

1. The fake STT/LLM/TTS prove architecture, not quality. Say "tested offline with deterministic fakes; real providers implemented but not run".
2. Latency figures in the repo are simulated. Never quote them as performance.
3. Why barge-in needs task cancellation plus an awaited cancel, and what the client must do (flush audio, echo cancellation).
4. Why confirmation lives in code, and why the yes-detector is an allow-list. Be ready to name its limits (English only, heuristic).
5. UTC storage and DST rejection, and the difference between absolute durations and local calendar days.
