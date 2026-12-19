"""PCM helpers, synthetic test-signal generators and safe WAV I/O.

Everything in the pipeline is 16 kHz, mono, signed 16-bit little-endian PCM
("pcm_s16le"). Fixing one format keeps the VAD thresholds meaningful and lets
us reject anything else at the door instead of resampling untrusted input.
"""

from __future__ import annotations

import io
import math
import random
import struct
import sys
import wave
from array import array
from collections.abc import Iterable, Iterator

SAMPLE_RATE = 16_000
SAMPLE_WIDTH = 2
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320
FRAME_BYTES = FRAME_SAMPLES * SAMPLE_WIDTH  # 640
INT16_MAX = 32767
MAX_WAV_BYTES = 10 * 1024 * 1024


class AudioError(ValueError):
    """Raised for malformed or out-of-policy audio."""


def bytes_to_samples(data: bytes) -> array[int]:
    """Decode PCM bytes to int16 samples; odd-length input is rejected."""
    if len(data) % SAMPLE_WIDTH:
        raise AudioError("pcm_s16le data must have an even number of bytes")
    samples = array("h")
    samples.frombytes(data)
    if sys.byteorder == "big":  # pragma: no cover - platform specific
        samples.byteswap()
    return samples


def samples_to_bytes(samples: Iterable[float]) -> bytes:
    """Encode int16 samples (clamped) to little-endian PCM bytes."""
    arr = array("h", (max(-32768, min(INT16_MAX, int(s))) for s in samples))
    if sys.byteorder == "big":  # pragma: no cover - platform specific
        arr.byteswap()
    return arr.tobytes()


def duration_s(data: bytes) -> float:
    return len(data) / (SAMPLE_WIDTH * SAMPLE_RATE)


def iter_frames(data: bytes) -> Iterator[bytes]:
    """Yield whole FRAME_BYTES frames; a trailing partial frame is dropped."""
    for i in range(0, len(data) - FRAME_BYTES + 1, FRAME_BYTES):
        yield data[i : i + FRAME_BYTES]


def clipping_ratio(data: bytes) -> float:
    """Fraction of samples at full scale; > ~1% usually means the input clipped."""
    samples = bytes_to_samples(data)
    if not samples:
        return 0.0
    clipped = sum(1 for s in samples if s >= INT16_MAX or s <= -32768)
    return clipped / len(samples)


# ---------------------------------------------------------------- generators
def tone(freq_hz: float, seconds: float, amplitude: float = 0.5) -> bytes:
    """Sine tone. amplitude is a 0..1 fraction of full scale."""
    n = int(SAMPLE_RATE * seconds)
    peak = amplitude * INT16_MAX
    return samples_to_bytes(
        [peak * math.sin(2 * math.pi * freq_hz * i / SAMPLE_RATE) for i in range(n)]
    )


def silence(seconds: float) -> bytes:
    return bytes(int(SAMPLE_RATE * seconds) * SAMPLE_WIDTH)


def noise(seconds: float, amplitude: float = 0.3, seed: int = 0) -> bytes:
    """Seeded white noise (deterministic)."""
    rng = random.Random(seed)  # noqa: S311  # nosec B311 - test signal, not security
    n = int(SAMPLE_RATE * seconds)
    peak = amplitude * INT16_MAX
    return samples_to_bytes([rng.uniform(-peak, peak) for _ in range(n)])


def clipped_tone(freq_hz: float, seconds: float) -> bytes:
    """Heavily over-driven sine so many samples hit full scale."""
    n = int(SAMPLE_RATE * seconds)
    return samples_to_bytes(
        [4.0 * INT16_MAX * math.sin(2 * math.pi * freq_hz * i / SAMPLE_RATE) for i in range(n)]
    )


# ----------------------------------------------------------------------- WAV
def pcm_to_wav(pcm: bytes) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(SAMPLE_WIDTH)
        w.setframerate(SAMPLE_RATE)
        w.writeframes(pcm)
    return buf.getvalue()


def wav_to_pcm(wav_bytes: bytes) -> bytes:
    """Parse a WAV, enforcing size and format limits. Never resamples."""
    if len(wav_bytes) > MAX_WAV_BYTES:
        raise AudioError(f"WAV larger than {MAX_WAV_BYTES} bytes")
    try:
        with wave.open(io.BytesIO(wav_bytes), "rb") as w:
            if w.getnchannels() != 1 or w.getsampwidth() != SAMPLE_WIDTH:
                raise AudioError("WAV must be mono 16-bit")
            if w.getframerate() != SAMPLE_RATE:
                raise AudioError(f"WAV sample rate must be {SAMPLE_RATE} Hz")
            return w.readframes(w.getnframes())
    except (wave.Error, EOFError, struct.error) as exc:
        raise AudioError(f"invalid WAV: {exc}") from exc
