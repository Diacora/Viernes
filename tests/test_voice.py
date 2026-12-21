from __future__ import annotations

import array
import base64
import math
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from google.genai._gaos.types.interactions.createmodelinteraction import CreateModelInteraction

from src.voice.audio_io import VoiceSessionController
from src.voice.interfaces import (
    AudioBuffer,
    AudioLevelFrame,
    SpeechPlaybackEvent,
    analyze_pcm16_frame,
)
from src.voice.sanitizer import TRUNCATION_SUFFIX, sanitize_for_speech
from src.voice.stt import GeminiAudioSTTProvider
from src.voice.tts import (
    EdgeTTSProvider,
    FallbackTTSProvider,
    WindowsSystemSpeechTTSProvider,
    iter_audio_level_frames,
)


def _generate_sine_pcm16(
    freq_hz: float,
    *,
    duration_s: float = 0.25,
    sample_rate: int = 16000,
    amplitude: float = 0.5,
) -> bytes:
    n_samples = int(sample_rate * duration_s)
    samples = array.array(
        "h",
        [
            int(max(-32767, min(32767, 32767.0 * amplitude * math.sin(2.0 * math.pi * freq_hz * i / sample_rate))))
            for i in range(n_samples)
        ],
    )
    return samples.tobytes()


class _FakeCaptureBackend:
    def __init__(self, *, available: bool = True, pcm_bytes: bytes | None = None) -> None:
        self.available = available
        self.pcm_bytes = pcm_bytes if pcm_bytes is not None else _generate_sine_pcm16(440.0)
        self.started = False
        self.start_count = 0
        self.stop_count = 0
        self._on_level: Any = None

    def is_available(self) -> bool:
        return self.available

    def start(self, *, on_level: Any, sample_rate: int = 16000) -> None:
        del sample_rate
        self.started = True
        self.start_count += 1
        self._on_level = on_level

    def emit_mic_level(self, frame: AudioLevelFrame) -> None:
        if self._on_level is not None:
            self._on_level(frame)

    def stop(self) -> AudioBuffer:
        self.started = False
        self.stop_count += 1
        self._on_level = None
        return AudioBuffer(pcm_bytes=self.pcm_bytes, sample_rate=16000, channels=1, sample_width=2)


class _FakePlaybackBackend:
    def __init__(self, *, available: bool = True, auto_finish: bool = False) -> None:
        self.available = available
        self.auto_finish = auto_finish
        self.playing = False
        self.play_count = 0
        self.stop_count = 0
        self.last_audio: AudioBuffer | None = None
        self._on_level: Any = None
        self._on_finished: Any = None
        self._on_error: Any = None

    def is_available(self) -> bool:
        return self.available

    def start_playback(
        self,
        audio: AudioBuffer,
        *,
        on_level: Any,
        on_finished: Any,
        on_error: Any,
    ) -> None:
        self.play_count += 1
        self.last_audio = audio
        self.playing = True
        self._on_level = on_level
        self._on_finished = on_finished
        self._on_error = on_error
        for frame in iter_audio_level_frames(audio, frame_ms=25)[:3]:
            on_level(frame)
        if self.auto_finish:
            self.playing = False
            on_finished()

    def finish_now(self) -> None:
        self.playing = False
        if self._on_finished is not None:
            cb = self._on_finished
            self._on_finished = None
            cb()

    def stop(self) -> None:
        self.playing = False
        self.stop_count += 1
        self._on_finished = None


class _FakeSTT:
    provider_name = "fake-stt"

    def __init__(self, result: str = "Hola asistente") -> None:
        self.result = result
        self.calls: list[AudioBuffer] = []

    def transcribe(self, audio: AudioBuffer, *, locale: str = "es") -> str:
        del locale
        self.calls.append(audio)
        return self.result


class _FakeTTS:
    provider_name = "fake-tts"

    def __init__(self, pcm: bytes | None = None) -> None:
        self.pcm = pcm if pcm is not None else _generate_sine_pcm16(520.0, duration_s=0.15)
        self.calls: list[str] = []

    def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
        del voice
        self.calls.append(text)
        return AudioBuffer(pcm_bytes=self.pcm, sample_rate=16000, channels=1, sample_width=2)


def test_sanitizer_cleans_markdown_ids_urls_iso_timestamps_and_truncates() -> None:
    raw = (
        "### Resumen diario\n"
        "- **Urgente** [1a2963452ac48a4c]: Revisa `config.yaml` en "
        "https://example.com/very/long/path?token=abc&id=99\n"
        "- Reunión programada para 2026-12-21T14:30:00-06:00\n"
        "```python\nprint('hola')\n```"
    )
    cleaned = sanitize_for_speech(raw)
    assert "###" not in cleaned
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "1a2963452ac48a4c" not in cleaned
    assert "https://" not in cleaned
    assert "un enlace" in cleaned
    assert "T14:30:00-06:00" not in cleaned
    assert "21 de diciembre a las 14:30" in cleaned
    assert "bloque de código" in cleaned

    # Long text truncation around ~450 chars with clear suffix
    long_text = " ".join(f"Oración número {idx} con detalles importantes." for idx in range(40))
    truncated = sanitize_for_speech(long_text, max_chars=450)
    assert len(truncated) <= 450
    assert truncated.endswith(TRUNCATION_SUFFIX)


@pytest.mark.parametrize(
    ("secret_input", "forbidden_fragment"),
    [
        ("Tu código OTP: 739201 expira en 3 minutos.", "739201"),
        ("Usa el reto otp 482910 para confirmar.", "482910"),
        ("Mi clave es AIzaSyD1234567890abcdefghijklmnop en env.", "AIzaSyD1234567890"),
        ("Token GitHub ghp_1234567890abcdefghij1234567890 listo.", "ghp_1234567890"),
        ("Header Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.aaa.bbb enviado.", "eyJhbGciOiJIUzI1"),
        ("password=SuperSecretValue99 para entrar.", "SuperSecretValue99"),
        ("contraseña: MiPassword2026 guardada.", "MiPassword2026"),
        ("oauth_token: ya29.a0AfH6SMBx1234567890abcdef", "ya29.a0AfH6SMBx"),
    ],
)
def test_sanitizer_blocks_otps_api_keys_tokens_and_passwords(
    secret_input: str,
    forbidden_fragment: str,
) -> None:
    cleaned = sanitize_for_speech(secret_input)
    assert forbidden_fragment not in cleaned
    assert "dato sensible oculto" in cleaned


def test_audio_analyzer_distinguishes_silence_and_frequency_bands() -> None:
    silent_frame = analyze_pcm16_frame(b"\x00\x00" * 400, sample_rate=16000)
    assert silent_frame == AudioLevelFrame(rms=0.0, low=0.0, mid=0.0, high=0.0)

    low_tone = analyze_pcm16_frame(_generate_sine_pcm16(140.0, duration_s=0.05), sample_rate=16000)
    mid_tone = analyze_pcm16_frame(_generate_sine_pcm16(1100.0, duration_s=0.05), sample_rate=16000)
    high_tone = analyze_pcm16_frame(_generate_sine_pcm16(3600.0, duration_s=0.05), sample_rate=16000)

    for frame in (low_tone, mid_tone, high_tone):
        assert 0.0 < frame.rms <= 1.0
        assert 0.0 <= frame.low <= 1.0
        assert 0.0 <= frame.mid <= 1.0
        assert 0.0 <= frame.high <= 1.0

    assert low_tone.low > low_tone.high
    assert mid_tone.mid > mid_tone.low
    assert high_tone.high > high_tone.low


def test_half_duplex_and_barge_in_flow() -> None:
    capture = _FakeCaptureBackend(available=True)
    playback = _FakePlaybackBackend(available=True, auto_finish=False)
    stt = _FakeSTT("Detente y revisa mi calendario")
    tts = _FakeTTS()

    states: list[str] = []
    levels: list[AudioLevelFrame] = []
    transcripts: list[str] = []
    playback_events: list[SpeechPlaybackEvent] = []

    controller = VoiceSessionController(
        stt_provider=stt,
        tts_provider=tts,
        capture_backend=capture,
        playback_backend=playback,
        on_state_change=states.append,
        on_audio_level=levels.append,
        on_transcript=transcripts.append,
        on_playback_event=playback_events.append,
        async_workers=False,
    )

    # 1. Start speaking -> mic stays closed (strict half-duplex)
    assert controller.speak("Hola, esta es una respuesta larga.") is True
    assert controller.is_speaking is True
    assert capture.started is False
    assert playback.playing is True
    assert states[-1] == "speaking"

    # 2. Barge-in: push-to-talk while speaking stops TTS immediately and enters listening
    assert controller.start_listening() is True
    assert controller.is_speaking is False
    assert controller.is_listening is True
    assert playback.playing is False
    assert playback.stop_count >= 1
    assert any(ev.kind == "stopped" for ev in playback_events)
    assert states[-1] == "listening"

    # 3. Strict half-duplex: speak() refuses to play while mic is actively capturing
    assert controller.speak("No debo interrumpir tu micrófono.") is False
    assert controller.is_speaking is False
    assert controller.is_listening is True

    # 4. Live mic levels flow while listening; stop transcribes cleanly
    capture.emit_mic_level(AudioLevelFrame(rms=0.6, low=0.4, mid=0.5, high=0.3))
    assert any(lvl.rms == pytest.approx(0.6) for lvl in levels)

    assert controller.stop_listening_and_transcribe() is True
    assert controller.is_listening is False
    assert transcripts == ["Detente y revisa mi calendario"]
    assert states[-1] == "idle"


def test_tts_fallback_to_windows_sapi_when_edge_fails() -> None:
    def _failing_edge_fetch(_text: str, _voice: str) -> bytes:
        raise ConnectionError("Sin conexión a internet")

    sample_buf = AudioBuffer(
        pcm_bytes=_generate_sine_pcm16(300.0, duration_s=0.1, sample_rate=22050),
        sample_rate=22050,
        channels=1,
        sample_width=2,
    )
    b64_wav = base64.b64encode(sample_buf.to_wav_bytes()).decode("ascii")

    def _fake_powershell_run(*_args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        assert kwargs.get("input") == "Hola sin red"
        return subprocess.CompletedProcess(args=["powershell"], returncode=0, stdout=b64_wav, stderr="")

    primary = EdgeTTSProvider(mp3_fetcher=_failing_edge_fetch)
    fallback = WindowsSystemSpeechTTSProvider(
        subprocess_runner=_fake_powershell_run,
        platform_name="win32",
    )
    provider = FallbackTTSProvider(primary=primary, fallback=fallback)

    result = provider.synthesize("Hola sin red")
    assert provider.last_provider_used == "windows-sapi"
    assert provider.last_primary_error is not None
    assert "Sin conexión" in provider.last_primary_error
    assert result.sample_rate == 22050
    assert len(result.pcm_bytes) == len(sample_buf.pcm_bytes)


def test_graceful_degradation_without_microphone_or_speakers() -> None:
    errors: list[str] = []
    states: list[str] = []

    controller = VoiceSessionController(
        stt_provider=_FakeSTT(),
        tts_provider=_FakeTTS(),
        capture_backend=_FakeCaptureBackend(available=False),
        playback_backend=_FakePlaybackBackend(available=False),
        on_state_change=states.append,
        on_error=errors.append,
        async_workers=False,
    )

    assert controller.start_listening() is False
    assert controller.is_listening is False
    assert states[-1] == "idle"
    assert any("micrófono" in err.lower() for err in errors)

    assert controller.speak("Hola mundo") is False
    assert controller.is_speaking is False
    assert any("salida de audio" in err.lower() for err in errors)


def test_stt_and_tts_keep_audio_strictly_in_ram_with_zero_wav_files_on_disk(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    @dataclass
    class _FakeIx:
        output_text: str

    captured_payloads: list[dict[str, Any]] = []

    class _FakeGenAIClient:
        def __init__(self) -> None:
            self.interactions = self

        def create(self, **kwargs: Any) -> _FakeIx:
            captured_payloads.append(dict(kwargs))
            # Validate payload strictly against official google-genai Interactions schema
            CreateModelInteraction.model_validate(kwargs)
            return _FakeIx(output_text="Abre YouTube por favor")

    stt = GeminiAudioSTTProvider(client=_FakeGenAIClient(), model="gemini-4-hydrogen")
    audio_in = AudioBuffer(
        pcm_bytes=_generate_sine_pcm16(500.0, duration_s=0.25, sample_rate=16000),
        sample_rate=16000,
        channels=1,
        sample_width=2,
    )
    transcript = stt.transcribe(audio_in, locale="es-MX")
    assert transcript == "Abre YouTube por favor"
    assert len(captured_payloads) == 1
    audio_block = captured_payloads[0]["input"][1]
    assert audio_block["type"] == "audio"
    assert audio_block["mime_type"] == "audio/wav"
    assert "sample_rate" not in audio_block
    assert "channels" not in audio_block

    # Also run EdgeTTSProvider with in-memory fetcher/decoder
    edge_tts = EdgeTTSProvider(
        mp3_fetcher=lambda _t, _v: b"ID3-fake-mp3-bytes",
        mp3_decoder=lambda _b, sr: AudioBuffer(
            pcm_bytes=_generate_sine_pcm16(440.0, duration_s=0.1, sample_rate=sr),
            sample_rate=sr,
            channels=1,
            sample_width=2,
        ),
    )
    synthesized = edge_tts.synthesize("Listo, abriendo el enlace.")
    assert len(synthesized.pcm_bytes) > 0

    # Zero audio files written to disk anywhere inside tmp_path
    assert list(tmp_path.rglob("*.wav")) == []
    assert list(tmp_path.rglob("*.mp3")) == []
