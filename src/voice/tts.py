from __future__ import annotations

import asyncio
import base64
import io
import os
import re
import subprocess
import sys
import wave
from collections.abc import Callable
from typing import Any

from src.voice.interfaces import AudioBuffer, AudioLevelFrame, TTSProvider, analyze_pcm16_frame

DEFAULT_EDGE_TTS_VOICE = "es-MX-DaliaNeural"
DEFAULT_EDGE_TTS_RATE = "+0%"
DEFAULT_EDGE_TTS_PITCH = "+0Hz"
DEFAULT_TTS_SAMPLE_RATE = 24000

_TTS_RATE_RE = re.compile(r"^([+-])(\d{1,3})%$")
_TTS_PITCH_RE = re.compile(r"^([+-])(\d{1,3})Hz$")


def validate_tts_rate(raw: str | None) -> str:
    """Validate edge-tts rate string (e.g. '+8%', '-10%') strictly to prevent SSML injection."""
    if raw is None or not raw.strip():
        return DEFAULT_EDGE_TTS_RATE
    cleaned = raw.strip()
    match = _TTS_RATE_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"VOICE_TTS_RATE inválido: '{raw}'. Usa formato con signo y '%', p. ej. '+0%', '+8%' o '-10%'."
        )
    magnitude = int(match.group(2))
    signed = -magnitude if match.group(1) == "-" else magnitude
    if not (-50 <= signed <= 100):
        raise ValueError(
            f"VOICE_TTS_RATE fuera de rango seguro (-50% a +100%): '{cleaned}'."
        )
    return cleaned


def validate_tts_pitch(raw: str | None) -> str:
    """Validate edge-tts pitch string (e.g. '+0Hz', '-10Hz') strictly to prevent SSML injection."""
    if raw is None or not raw.strip():
        return DEFAULT_EDGE_TTS_PITCH
    cleaned = raw.strip()
    match = _TTS_PITCH_RE.fullmatch(cleaned)
    if not match:
        raise ValueError(
            f"VOICE_TTS_PITCH inválido: '{raw}'. Usa formato con signo y 'Hz', p. ej. '+0Hz', '+5Hz' o '-5Hz'."
        )
    magnitude = int(match.group(2))
    signed = -magnitude if match.group(1) == "-" else magnitude
    if not (-100 <= signed <= 100):
        raise ValueError(
            f"VOICE_TTS_PITCH fuera de rango seguro (-100Hz a +100Hz): '{cleaned}'."
        )
    return cleaned


def short_provider_tag(provider_name: str) -> str:
    """Normalize provider identifier for concise debug telemetry logs."""
    cleaned = (provider_name or "").strip().lower()
    if cleaned in {"edge-tts", "edge"}:
        return "edge"
    if cleaned in {"windows-sapi", "sapi"}:
        return "sapi"
    return cleaned or "tts"

_POWERSHELL_SAPI_SCRIPT = r"""
[Console]::InputEncoding = [System.Text.Encoding]::UTF8
$text = [Console]::In.ReadToEnd()
if ([string]::IsNullOrWhiteSpace($text)) { exit 0 }
Add-Type -AssemblyName System.Speech
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$preferred = $env:ASSISTANT_SAPI_VOICE
$selected = $null
if (-not [string]::IsNullOrWhiteSpace($preferred)) {
    $selected = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Name -eq $preferred } | Select-Object -First 1
}
if (-not $selected) {
    $selected = $synth.GetInstalledVoices() | Where-Object { $_.Enabled -and $_.VoiceInfo.Culture.Name -like 'es*' } | Select-Object -First 1
}
if ($selected) { $synth.SelectVoice($selected.VoiceInfo.Name) }
$ms = New-Object System.IO.MemoryStream
$synth.SetOutputToWaveStream($ms)
$synth.Speak($text)
$synth.Dispose()
[Convert]::ToBase64String($ms.ToArray())
""".strip()


def _decode_mp3_to_pcm16_in_memory(
    mp3_bytes: bytes,
    *,
    sample_rate: int = DEFAULT_TTS_SAMPLE_RATE,
) -> AudioBuffer:
    """Decode MP3 bytes strictly in RAM into 16-bit mono PCM using miniaudio."""
    if not mp3_bytes:
        return AudioBuffer(pcm_bytes=b"", sample_rate=sample_rate, channels=1, sample_width=2)

    import miniaudio

    decoded = miniaudio.decode(
        mp3_bytes,
        output_format=miniaudio.SampleFormat.SIGNED16,
        nchannels=1,
        sample_rate=sample_rate,
    )
    return AudioBuffer(
        pcm_bytes=bytes(decoded.samples),
        sample_rate=int(decoded.sample_rate),
        channels=int(decoded.nchannels),
        sample_width=2,
    )


def _parse_wav_bytes_to_audio_buffer(wav_bytes: bytes) -> AudioBuffer:
    if not wav_bytes:
        return AudioBuffer(pcm_bytes=b"", sample_rate=DEFAULT_TTS_SAMPLE_RATE, channels=1, sample_width=2)
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        return AudioBuffer(
            pcm_bytes=wf.readframes(wf.getnframes()),
            sample_rate=wf.getframerate(),
            channels=wf.getnchannels(),
            sample_width=wf.getsampwidth(),
        )


def _run_coroutine_isolated(coro: Any) -> Any:
    loop = asyncio.new_event_loop()
    try:
        return loop.run_until_complete(coro)
    finally:
        loop.close()


class EdgeTTSProvider:
    """Primary neural TTS provider using edge-tts + in-memory miniaudio decoding."""

    provider_name = "edge-tts"

    def __init__(
        self,
        *,
        voice: str | None = None,
        rate: str | None = None,
        pitch: str | None = None,
        sample_rate: int = DEFAULT_TTS_SAMPLE_RATE,
        mp3_fetcher: Callable[[str, str], bytes] | None = None,
        mp3_decoder: Callable[[bytes, int], AudioBuffer] | None = None,
    ) -> None:
        self.voice = (voice or os.getenv("VOICE_TTS_NAME") or DEFAULT_EDGE_TTS_VOICE).strip()
        raw_rate = rate if rate is not None else os.getenv("VOICE_TTS_RATE")
        raw_pitch = pitch if pitch is not None else os.getenv("VOICE_TTS_PITCH")
        self.rate = validate_tts_rate(raw_rate)
        self.pitch = validate_tts_pitch(raw_pitch)
        self.sample_rate = int(sample_rate)
        self._mp3_fetcher = mp3_fetcher
        self._mp3_decoder = mp3_decoder

    def _fetch_mp3_bytes(self, text: str, voice_name: str) -> bytes:
        if self._mp3_fetcher is not None:
            return self._mp3_fetcher(text, voice_name)

        import edge_tts

        async def _collect() -> bytes:
            communicate = edge_tts.Communicate(
                text=text,
                voice=voice_name,
                rate=self.rate,
                pitch=self.pitch,
            )
            chunks = bytearray()
            async for chunk in communicate.stream():
                if chunk.get("type") == "audio":
                    data = chunk.get("data")
                    if isinstance(data, (bytes, bytearray)):
                        chunks.extend(data)
            return bytes(chunks)

        return bytes(_run_coroutine_isolated(_collect()))

    def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
        cleaned = text.strip()
        if not cleaned:
            return AudioBuffer(pcm_bytes=b"", sample_rate=self.sample_rate, channels=1, sample_width=2)

        selected_voice = (voice or self.voice).strip()
        mp3_bytes = self._fetch_mp3_bytes(cleaned, selected_voice)
        if not mp3_bytes:
            raise RuntimeError("edge-tts devolvió una respuesta de audio vacía.")

        if self._mp3_decoder is not None:
            return self._mp3_decoder(mp3_bytes, self.sample_rate)
        return _decode_mp3_to_pcm16_in_memory(mp3_bytes, sample_rate=self.sample_rate)


class WindowsSystemSpeechTTSProvider:
    """Offline Windows System.Speech TTS fallback producing pure in-memory WAV PCM."""

    provider_name = "windows-sapi"

    def __init__(
        self,
        *,
        voice_name: str | None = None,
        timeout_seconds: float = 20.0,
        subprocess_runner: Callable[..., subprocess.CompletedProcess[str]] | None = None,
        platform_name: str | None = None,
    ) -> None:
        self.voice_name = (voice_name or os.getenv("VOICE_OFFLINE_SAPI_NAME") or "").strip()
        self.timeout_seconds = float(timeout_seconds)
        self._runner = subprocess_runner if subprocess_runner is not None else subprocess.run
        self._platform = platform_name if platform_name is not None else sys.platform

    def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
        cleaned = text.strip()
        if not cleaned:
            return AudioBuffer(pcm_bytes=b"", sample_rate=22050, channels=1, sample_width=2)
        if not self._platform.startswith("win"):
            raise RuntimeError("Windows System.Speech solo está disponible en Windows.")

        env = dict(os.environ)
        chosen = (voice or self.voice_name).strip()
        if chosen:
            env["ASSISTANT_SAPI_VOICE"] = chosen

        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        completed = self._runner(
            ["powershell", "-NoProfile", "-Command", _POWERSHELL_SAPI_SCRIPT],
            input=cleaned,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=self.timeout_seconds,
            env=env,
            creationflags=creation_flags,
        )
        if completed.returncode != 0:
            err_msg = (completed.stderr or "").strip() or f"exit={completed.returncode}"
            raise RuntimeError(f"Error en Windows System.Speech: {err_msg}")

        b64_wav = (completed.stdout or "").strip()
        if not b64_wav:
            raise RuntimeError("Windows System.Speech no generó audio.")

        wav_bytes = base64.b64decode(b64_wav)
        return _parse_wav_bytes_to_audio_buffer(wav_bytes)


class FallbackTTSProvider:
    """Tries primary neural TTS (edge-tts) and falls back seamlessly to offline Windows SAPI."""

    provider_name = "fallback-tts"

    def __init__(
        self,
        *,
        primary: TTSProvider | None = None,
        fallback: TTSProvider | None = None,
    ) -> None:
        self.primary: TTSProvider = primary if primary is not None else EdgeTTSProvider()
        self.fallback: TTSProvider = (
            fallback if fallback is not None else WindowsSystemSpeechTTSProvider()
        )
        self.last_provider_used: str = ""
        self.last_primary_error: str | None = None

    def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
        try:
            audio = self.primary.synthesize(text, voice=voice)
            if not audio.pcm_bytes:
                raise RuntimeError("Primary TTS returned empty audio.")
            self.last_provider_used = self.primary.provider_name
            self.last_primary_error = None
            return audio
        except Exception as exc:
            self.last_primary_error = str(exc)
            # Do not pass Edge voice IDs into Windows SAPI voice selection
            audio = self.fallback.synthesize(text, voice=None)
            self.last_provider_used = self.fallback.provider_name
            return audio


def iter_audio_level_frames(
    audio: AudioBuffer,
    *,
    frame_ms: int = 25,
) -> list[AudioLevelFrame]:
    """Slice an in-memory PCM16 AudioBuffer into synchronized ~40 Hz AudioLevelFrames."""
    if not audio.pcm_bytes or audio.sample_rate <= 0 or audio.sample_width != 2:
        return []
    bytes_per_frame = max(2, audio.channels * audio.sample_width)
    frames_per_chunk = max(1, int(audio.sample_rate * (frame_ms / 1000.0)))
    chunk_bytes = frames_per_chunk * bytes_per_frame

    levels: list[AudioLevelFrame] = []
    for offset in range(0, len(audio.pcm_bytes), chunk_bytes):
        chunk = audio.pcm_bytes[offset : offset + chunk_bytes]
        levels.append(
            analyze_pcm16_frame(
                chunk,
                sample_rate=audio.sample_rate,
                channels=audio.channels,
            )
        )
    return levels
