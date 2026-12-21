from __future__ import annotations

import array
import io
import math
import sys
import wave
from dataclasses import dataclass
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, field_validator


def clamp_unit(value: float) -> float:
    """Clamp any finite float into [0.0, 1.0]; non-finite inputs collapse to 0.0."""
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(numeric):
        return 0.0
    if numeric < 0.0:
        return 0.0
    if numeric > 1.0:
        return 1.0
    return numeric


class AudioLevelFrame(BaseModel):
    """Normalized real-time audio envelope and 3-band spectral energy (0.0..1.0)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    rms: float = 0.0
    low: float = 0.0
    mid: float = 0.0
    high: float = 0.0

    @field_validator("rms", "low", "mid", "high", mode="before")
    @classmethod
    def _clamp_component(cls, value: object) -> float:
        return clamp_unit(value)  # type: ignore[arg-type]


ZERO_AUDIO_LEVEL = AudioLevelFrame(rms=0.0, low=0.0, mid=0.0, high=0.0)


@dataclass(frozen=True)
class AudioBuffer:
    """In-memory raw PCM audio container (never persisted to disk)."""

    pcm_bytes: bytes
    sample_rate: int = 16000
    channels: int = 1
    sample_width: int = 2  # bytes per sample (2 == signed 16-bit LE PCM)

    @property
    def frame_count(self) -> int:
        bytes_per_frame = max(1, self.channels * self.sample_width)
        return len(self.pcm_bytes) // bytes_per_frame

    @property
    def duration_seconds(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return self.frame_count / float(self.sample_rate)

    def to_wav_bytes(self) -> bytes:
        """Encode PCM bytes into an in-memory RIFF/WAV byte buffer."""
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(self.channels)
            wf.setsampwidth(self.sample_width)
            wf.setframerate(self.sample_rate)
            wf.writeframes(self.pcm_bytes)
        return buf.getvalue()


class SpeechPlaybackEvent(BaseModel):
    """Lifecycle and telemetry event emitted by the TTS playback pipeline."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["started", "level", "finished", "stopped", "error"]
    provider: str = ""
    level: AudioLevelFrame | None = None
    text: str | None = None
    error: str | None = None


class STTProvider(Protocol):
    """Speech-to-text provider consuming in-memory AudioBuffer objects."""

    provider_name: str

    def transcribe(self, audio: AudioBuffer, *, locale: str = "es") -> str:
        """Return literal transcript text for an in-memory audio buffer."""
        ...


class TTSProvider(Protocol):
    """Text-to-speech provider synthesizing in-memory AudioBuffer objects."""

    provider_name: str

    def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
        """Return an in-memory PCM AudioBuffer for the given sanitized text."""
        ...


def _radix2_fft(real_samples: list[float]) -> list[complex]:
    """Iterative Cooley-Tukey radix-2 FFT (power-of-two length, zero dependencies)."""
    n = len(real_samples)
    if n <= 1:
        return [complex(v, 0.0) for v in real_samples]

    # Bit-reversal permutation
    data = [complex(v, 0.0) for v in real_samples]
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            data[i], data[j] = data[j], data[i]

    size = 2
    while size <= n:
        half = size >> 1
        angle_step = -2.0 * math.pi / size
        w_step = complex(math.cos(angle_step), math.sin(angle_step))
        for start in range(0, n, size):
            w = 1.0 + 0.0j
            for offset in range(half):
                u = data[start + offset]
                t = w * data[start + offset + half]
                data[start + offset] = u + t
                data[start + offset + half] = u - t
                w *= w_step
        size <<= 1
    return data


def _compress_energy(raw_value: float, *, gain: float = 3.2) -> float:
    """Apply gentle perceptual curve so conversational speech sits cleanly in 0.15..0.92."""
    if raw_value <= 1e-5:
        return 0.0
    scaled = raw_value * gain
    return clamp_unit(scaled / (1.0 + scaled * 0.65))


def analyze_pcm16_frame(
    pcm_bytes: bytes,
    *,
    sample_rate: int = 16000,
    channels: int = 1,
) -> AudioLevelFrame:
    """Compute normalized RMS + 3 vocal frequency bands from a signed 16-bit LE PCM chunk."""
    usable_len = len(pcm_bytes) - (len(pcm_bytes) % 2)
    if usable_len < 2 or sample_rate <= 0:
        return ZERO_AUDIO_LEVEL

    raw_samples = array.array("h")
    raw_samples.frombytes(pcm_bytes[:usable_len])
    if sys.byteorder != "little":
        raw_samples.byteswap()

    stride = max(1, channels)
    mono = [raw_samples[i] / 32768.0 for i in range(0, len(raw_samples), stride)]
    if not mono:
        return ZERO_AUDIO_LEVEL

    # Use up to the latest 256 contiguous samples to preserve exact sample_rate (no aliasing)
    fft_n = 256
    window_samples = mono[-fft_n:]
    n_actual = len(window_samples)
    rms_raw = math.sqrt(sum(s * s for s in window_samples) / n_actual)
    if rms_raw < 0.002:
        return ZERO_AUDIO_LEVEL

    # Apply Hann window and zero-pad to fft_n if chunk is shorter than 256 samples
    if n_actual > 1:
        padded = [
            window_samples[i] * (0.5 * (1.0 - math.cos((2.0 * math.pi * i) / (n_actual - 1))))
            for i in range(n_actual)
        ]
    else:
        padded = list(window_samples)
    if len(padded) < fft_n:
        padded.extend([0.0] * (fft_n - len(padded)))

    spectrum = _radix2_fft(padded)
    scale = 2.0 / max(1, n_actual)
    bin_hz = sample_rate / float(fft_n)

    low_sq = 0.0
    mid_sq = 0.0
    high_sq = 0.0
    for k in range(1, fft_n // 2):
        freq = k * bin_hz
        mag = abs(spectrum[k]) * scale
        energy = mag * mag
        if 70.0 <= freq < 340.0:
            low_sq += energy
        elif 340.0 <= freq < 1850.0:
            mid_sq += energy
        elif 1850.0 <= freq <= 6000.0:
            high_sq += energy

    return AudioLevelFrame(
        rms=_compress_energy(rms_raw, gain=3.4),
        low=_compress_energy(math.sqrt(low_sq), gain=4.2),
        mid=_compress_energy(math.sqrt(mid_sq), gain=4.4),
        high=_compress_energy(math.sqrt(high_sq), gain=5.0),
    )
