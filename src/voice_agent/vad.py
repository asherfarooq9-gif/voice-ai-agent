"""Energy + zero-crossing-rate voice activity detection and utterance endpointing.

No ML model: this is a deliberately simple, inspectable detector. Documented
thresholds (all configurable, see ``VadConfig``):

* ``energy_db_threshold = -40 dBFS`` RMS per 20 ms frame. Below this a frame is
  treated as silence/room noise. A full-scale sine is about -3 dBFS.
* ``zcr_max = 0.35`` zero crossings per sample. Voiced speech sits well below
  0.2; broadband hiss approaches 0.5. Frames above the ceiling are rejected as
  noise. Trade-off: loud unvoiced fricatives ("s", "f") can exceed it and be
  missed; the hangover below bridges those short gaps inside a word.
* ``start_frames = 6`` (120 ms) consecutive speech frames before an utterance
  starts, so clicks and single noisy frames do not trigger barge-in.
* ``end_silence_frames = 30`` (600 ms) of non-speech ends the utterance.
* ``max_utterance_frames = 750`` (15 s) force-ends a never-ending utterance so
  memory per connection stays bounded.

These values are untuned defaults for synthetic signals, not tuned on real
speech or measured for accuracy.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from enum import Enum

from voice_agent.audio import FRAME_BYTES, FRAME_SAMPLES, bytes_to_samples


@dataclass(frozen=True)
class VadConfig:
    energy_db_threshold: float = -40.0
    zcr_max: float = 0.35
    start_frames: int = 6
    end_silence_frames: int = 30
    max_utterance_frames: int = 750
    preroll_frames: int = 10

    def __post_init__(self) -> None:
        if min(self.start_frames, self.end_silence_frames, self.max_utterance_frames) < 1:
            raise ValueError("frame counts must be >= 1")
        if self.preroll_frames < 0:
            raise ValueError("preroll_frames must be >= 0")


def frame_features(frame: bytes) -> tuple[float, float]:
    """Return (rms_dbfs, zero_crossing_rate) for one frame."""
    samples = bytes_to_samples(frame)
    n = len(samples)
    if n == 0:
        return -120.0, 0.0
    mean_sq = sum(s * s for s in samples) / n
    rms = math.sqrt(mean_sq) / 32768.0
    db = 20 * math.log10(rms) if rms > 0 else -120.0
    crossings = sum(1 for a, b in zip(samples, samples[1:], strict=False) if (a < 0) != (b < 0))
    return db, crossings / max(n - 1, 1)


def is_speech(frame: bytes, cfg: VadConfig) -> bool:
    db, zcr = frame_features(frame)
    return db >= cfg.energy_db_threshold and zcr <= cfg.zcr_max


class VadEventKind(Enum):
    SPEECH_START = "speech_start"
    SPEECH_END = "speech_end"


class EndReason(Enum):
    SILENCE = "silence"
    MAX_LENGTH = "max_length"


@dataclass(frozen=True)
class VadEvent:
    kind: VadEventKind
    audio: bytes = b""
    reason: EndReason | None = None


@dataclass
class Endpointer:
    """Turns a stream of arbitrary-size PCM chunks into utterance events."""

    cfg: VadConfig = field(default_factory=VadConfig)
    _partial: bytes = b""
    _preroll: deque[bytes] = field(init=False)
    _utterance: list[bytes] = field(default_factory=list)
    _in_speech: bool = False
    _pending: int = 0
    _silence: int = 0

    def __post_init__(self) -> None:
        self._preroll = deque(maxlen=self.cfg.start_frames + self.cfg.preroll_frames)

    @property
    def in_speech(self) -> bool:
        return self._in_speech

    def reset(self) -> None:
        self._partial = b""
        self._preroll.clear()
        self._utterance = []
        self._in_speech = False
        self._pending = 0
        self._silence = 0

    def feed(self, chunk: bytes) -> list[VadEvent]:
        """Consume a chunk of any length (odd lengths are carried over)."""
        data = self._partial + chunk
        whole = len(data) - len(data) % FRAME_BYTES
        self._partial = data[whole:]
        events: list[VadEvent] = []
        for i in range(0, whole, FRAME_BYTES):
            events.extend(self._process_frame(data[i : i + FRAME_BYTES]))
        return events

    def flush(self) -> list[VadEvent]:
        """End of stream: close any open utterance (e.g. WAV ended mid-speech)."""
        if self._partial:
            pad = bytes(FRAME_SAMPLES * 2 - len(self._partial))
            events = self._process_frame(self._partial + pad)
            self._partial = b""
        else:
            events = []
        if self._in_speech:
            events.append(self._end(EndReason.SILENCE))
        return events

    def _process_frame(self, frame: bytes) -> list[VadEvent]:
        speech = is_speech(frame, self.cfg)
        if not self._in_speech:
            self._preroll.append(frame)
            self._pending = self._pending + 1 if speech else 0
            if self._pending < self.cfg.start_frames:
                return []
            self._in_speech = True
            self._utterance = list(self._preroll)
            self._preroll.clear()
            self._pending = 0
            self._silence = 0
            return [VadEvent(VadEventKind.SPEECH_START)]
        self._utterance.append(frame)
        self._silence = 0 if speech else self._silence + 1
        if self._silence >= self.cfg.end_silence_frames:
            return [self._end(EndReason.SILENCE)]
        if len(self._utterance) >= self.cfg.max_utterance_frames:
            return [self._end(EndReason.MAX_LENGTH)]
        return []

    def _end(self, reason: EndReason) -> VadEvent:
        audio = b"".join(self._utterance)
        self._utterance = []
        self._in_speech = False
        self._silence = 0
        self._pending = 0
        return VadEvent(VadEventKind.SPEECH_END, audio=audio, reason=reason)
