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

from src.voice.audio_io import (
    VadConfig,
    VoiceSessionController,
    _pcm16_peak_compressed_rms,
)
from src.voice.interfaces import (
    AudioBuffer,
    AudioLevelFrame,
    SpeechPlaybackEvent,
    adapt_pcm16_buffer,
    analyze_pcm16_frame,
)
from src.voice.sanitizer import TRUNCATION_SUFFIX, chunk_sentences, sanitize_for_speech
from src.voice.stt import GeminiAudioSTTProvider
from src.voice.tts import (
    EdgeTTSProvider,
    FallbackTTSProvider,
    WindowsSystemSpeechTTSProvider,
    iter_audio_level_frames,
    validate_tts_pitch,
    validate_tts_rate,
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
    assert "21 de diciembre a las dos y media de la tarde" in cleaned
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


def test_chunk_sentences_splits_cleanly_and_preserves_abbreviations_and_decimals() -> None:
    text = (
        "Hola, tienes 3.14 horas libres hoy. "
        "Puedes revisar p. ej. tu correo urgente! "
        "¿Quieres que abra el calendario ahora?"
    )
    chunks = chunk_sentences(text, max_chunk_chars=120)
    assert len(chunks) == 3
    assert chunks[0] == "Hola, tienes 3.14 horas libres hoy."
    assert chunks[1] == "Puedes revisar p. ej. tu correo urgente!"
    assert chunks[2] == "¿Quieres que abra el calendario ahora?"

    # Very long single sentence splits cleanly at clause/word boundary
    long_sentence = (
        "Primera cláusula larga con varios detalles importantes, "
        "segunda cláusula adicional con contexto extra, "
        "tercera cláusula final para cerrar el resumen."
    )
    long_chunks = chunk_sentences(long_sentence, max_chunk_chars=75)
    assert len(long_chunks) >= 2
    assert all(len(c) <= 75 for c in long_chunks)
    assert chunk_sentences("   ") == []


def test_pipelined_sentence_streaming_telemetry_and_immediate_barge_in(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import threading
    import time

    monkeypatch.chdir(tmp_path)

    chunk0_started_playing = threading.Event()
    release_chunk1_synth = threading.Event()
    chunk1_synth_entered = threading.Event()

    class _PipelinedTTS:
        provider_name = "edge-tts"

        def __init__(self) -> None:
            self.calls: list[str] = []

        def synthesize(self, text: str, *, voice: str | None = None) -> AudioBuffer:
            del voice
            self.calls.append(text)
            if len(self.calls) == 2:
                chunk1_synth_entered.set()
                release_chunk1_synth.wait(timeout=3.0)
            return AudioBuffer(
                pcm_bytes=_generate_sine_pcm16(440.0, duration_s=0.1, sample_rate=24000),
                sample_rate=24000,
                channels=1,
                sample_width=2,
            )

    class _GaplessFakePlayback:
        def __init__(self) -> None:
            self.started_chunks: list[AudioBuffer] = []
            self.appended_chunks: list[AudioBuffer] = []
            self.eof_marked = False
            self.stop_calls = 0

        def is_available(self) -> bool:
            return True

        def start_playback(
            self,
            audio: AudioBuffer,
            *,
            on_level: Any,
            on_finished: Any,
            on_error: Any,
            stream_eof: bool = True,
        ) -> None:
            del on_level, on_finished, on_error, stream_eof
            self.started_chunks.append(audio)
            chunk0_started_playing.set()

        def append_audio(self, audio: AudioBuffer) -> None:
            self.appended_chunks.append(audio)

        def mark_stream_end(self) -> None:
            self.eof_marked = True

        def stop(self) -> None:
            self.stop_calls += 1

    capture = _FakeCaptureBackend(available=True)
    playback = _GaplessFakePlayback()
    tts = _PipelinedTTS()
    logs: list[str] = []

    controller = VoiceSessionController(
        stt_provider=_FakeSTT("Consulta rápida"),
        tts_provider=tts,
        capture_backend=capture,
        playback_backend=playback,
        log_fn=logs.append,
        async_workers=True,
    )
    try:
        # First sentence MUST start playing BEFORE sentence 2 finishes synthesizing!
        secret_like = "Listo, tu agenda está libre hoy. La segunda frase incluye código OTP: 918273."
        assert controller.speak(secret_like, agent_ms=345) is True
        assert chunk0_started_playing.wait(timeout=2.0)
        assert chunk1_synth_entered.wait(timeout=2.0)
        assert len(playback.started_chunks) == 1
        assert len(playback.appended_chunks) == 0

        # Telemetry log reports timing/provider/rate without leaking spoken text or OTP
        assert len(logs) == 1
        assert "[voice]" in logs[0]
        assert "agent_ms=345" in logs[0]
        assert "tts_first_chunk_ms=" in logs[0]
        assert "provider=edge" in logs[0]
        assert "rate=24000" in logs[0]
        assert "918273" not in logs[0]
        assert "agenda" not in logs[0]

        # Immediate barge-in while chunk 1 is still synthesizing cancels cleanly
        assert controller.start_listening() is True
        assert controller.is_speaking is False
        assert controller.is_listening is True
        assert playback.stop_calls >= 1

        release_chunk1_synth.set()
        time.sleep(0.05)
        # Cancelled generation MUST NOT append chunk 1 after barge-in
        assert playback.appended_chunks == []
        assert playback.eof_marked is False

        assert list(tmp_path.rglob("*.wav")) == []
        assert list(tmp_path.rglob("*.mp3")) == []
    finally:
        release_chunk1_synth.set()
        controller.shutdown()


def test_fallback_edge_to_sapi_reports_sapi_in_telemetry_and_resamples_in_ram(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)

    sample_buf = AudioBuffer(
        pcm_bytes=_generate_sine_pcm16(330.0, duration_s=0.1, sample_rate=22050),
        sample_rate=22050,
        channels=1,
        sample_width=2,
    )
    b64_wav = base64.b64encode(sample_buf.to_wav_bytes()).decode("ascii")

    def _fake_ps(*_args: Any, **_kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=["powershell"], returncode=0, stdout=b64_wav, stderr="")

    fallback_tts = FallbackTTSProvider(
        primary=EdgeTTSProvider(mp3_fetcher=lambda _t, _v: (_ for _ in ()).throw(ConnectionError("offline"))),
        fallback=WindowsSystemSpeechTTSProvider(subprocess_runner=_fake_ps, platform_name="win32"),
    )
    logs: list[str] = []
    playback = _FakePlaybackBackend(available=True, auto_finish=True)
    controller = VoiceSessionController(
        stt_provider=_FakeSTT(),
        tts_provider=fallback_tts,
        capture_backend=_FakeCaptureBackend(available=True),
        playback_backend=playback,
        log_fn=logs.append,
        async_workers=False,
    )

    assert controller.speak("Respuesta con respaldo local.", agent_ms=120) is True
    assert fallback_tts.last_provider_used == "windows-sapi"
    assert len(logs) == 1
    assert "provider=sapi" in logs[0]
    assert "rate=22050" in logs[0]
    assert "agent_ms=120" in logs[0]

    # Verify in-RAM PCM adaptation (e.g. 22050 mono -> 48000 stereo for WASAPI)
    adapted = adapt_pcm16_buffer(sample_buf, target_sample_rate=48000, target_channels=2)
    assert adapted.sample_rate == 48000
    assert adapted.channels == 2
    assert adapted.sample_width == 2
    assert adapted.duration_seconds == pytest.approx(sample_buf.duration_seconds, abs=0.01)

    assert list(tmp_path.rglob("*.wav")) == []
    assert list(tmp_path.rglob("*.mp3")) == []


def test_vad_ambient_calibration_auto_stop_brief_pause_no_speech_and_max_cap() -> None:
    now = [100.0]

    def _clock() -> float:
        return now[0]

    def _step(
        capture: _FakeCaptureBackend,
        *,
        dt_s: float,
        rms: float,
        steps: int = 1,
    ) -> None:
        inc = dt_s / steps
        for _ in range(steps):
            now[0] += inc
            capture.emit_mic_level(AudioLevelFrame(rms=rms, low=rms, mid=rms, high=rms * 0.5))

    # 1. Constant room noise calibration (~0.09) -> dynamic start_thr=0.18, end_thr<start_thr; noise never triggers STT
    capture1 = _FakeCaptureBackend(available=True)
    stt1 = _FakeSTT("Nunca debe llamarse")
    states1: list[str] = []
    vad_logs1: list[str] = []
    ctrl1 = VoiceSessionController(
        stt_provider=stt1,
        tts_provider=_FakeTTS(),
        capture_backend=capture1,
        playback_backend=_FakePlaybackBackend(available=True),
        on_state_change=states1.append,
        log_fn=vad_logs1.append,
        vad_config=VadConfig(),
        clock=_clock,
        async_workers=False,
    )
    assert ctrl1.start_listening() is True
    _step(capture1, dt_s=0.32, rms=0.09, steps=8)  # calibration ~320 ms
    assert ctrl1.vad_noise_floor == pytest.approx(0.09)
    assert ctrl1.vad_start_threshold == pytest.approx(0.18)
    assert ctrl1.vad_end_threshold < ctrl1.vad_start_threshold
    assert ctrl1.speech_detected is False
    # Continuing noise at 0.14 (< 0.18) up to 6.1 s aborts cleanly with ZERO STT calls
    _step(capture1, dt_s=5.9, rms=0.14, steps=30)
    assert ctrl1.is_listening is False
    assert states1[-1] == "idle"
    assert stt1.calls == []
    assert any(line.startswith("[vad]") and "reason=no_speech" in line for line in vad_logs1)

    # 2. Real speech -> brief pause (0.6 s < 0.8 s) DOES NOT cut -> 1.8 s silence auto-sends!
    capture2 = _FakeCaptureBackend(available=True)
    stt2 = _FakeSTT("Abre mi calendario")
    transcripts2: list[str] = []
    states2: list[str] = []
    ctrl2 = VoiceSessionController(
        stt_provider=stt2,
        tts_provider=_FakeTTS(),
        capture_backend=capture2,
        playback_backend=_FakePlaybackBackend(available=True),
        on_state_change=states2.append,
        on_transcript=transcripts2.append,
        vad_config=VadConfig(),
        clock=_clock,
        async_workers=False,
    )
    assert ctrl2.start_listening() is True
    _step(capture2, dt_s=0.32, rms=0.02, steps=8)  # quiet room -> start_thr min 0.08
    assert ctrl2.vad_start_threshold == pytest.approx(0.08)
    assert ctrl2.vad_end_threshold == pytest.approx(0.04)

    # Sustained speech >= 140 ms sets speech_detected = True
    _step(capture2, dt_s=0.25, rms=0.45, steps=5)
    assert ctrl2.speech_detected is True
    assert ctrl2.is_listening is True

    # Brief pause (0.6 s < 0.8 s) MUST NOT cut recording
    _step(capture2, dt_s=0.60, rms=0.02, steps=6)
    assert ctrl2.is_listening is True
    assert stt2.calls == []

    # Speech resumes -> resets silence timer
    _step(capture2, dt_s=0.30, rms=0.42, steps=3)
    assert ctrl2.is_listening is True

    # Continuous silence >= 1.8 s (measured from first silent frame) triggers auto-stop + STT
    _step(capture2, dt_s=1.5, rms=0.02, steps=15)
    assert ctrl2.is_listening is True
    _step(capture2, dt_s=0.45, rms=0.02, steps=5)
    assert ctrl2.is_listening is False
    assert len(stt2.calls) == 1
    assert transcripts2 == ["Abre mi calendario"]
    assert states2[-1] == "idle"

    # 3. Hard max duration cap (~25 s) terminates continuous speech cleanly
    capture3 = _FakeCaptureBackend(available=True)
    stt3 = _FakeSTT("Dictado largo")
    transcripts3: list[str] = []
    ctrl3 = VoiceSessionController(
        stt_provider=stt3,
        tts_provider=_FakeTTS(),
        capture_backend=capture3,
        playback_backend=_FakePlaybackBackend(available=True),
        on_transcript=transcripts3.append,
        vad_config=VadConfig(max_record_ms=25000.0),
        clock=_clock,
        async_workers=False,
    )
    assert ctrl3.start_listening() is True
    _step(capture3, dt_s=0.32, rms=0.02, steps=4)
    _step(capture3, dt_s=0.30, rms=0.45, steps=3)
    assert ctrl3.speech_detected is True
    _step(capture3, dt_s=24.5, rms=0.45, steps=25)
    assert ctrl3.is_listening is False
    assert len(stt3.calls) == 1
    assert transcripts3 == ["Dictado largo"]


def test_toggle_listening_semantics_idle_listening_and_speaking() -> None:
    now = [10.0]
    capture = _FakeCaptureBackend(available=True)
    playback = _FakePlaybackBackend(available=True, auto_finish=False)
    stt = _FakeSTT("Envío manual")
    transcripts: list[str] = []
    states: list[str] = []

    ctrl = VoiceSessionController(
        stt_provider=stt,
        tts_provider=_FakeTTS(),
        capture_backend=capture,
        playback_backend=playback,
        on_state_change=states.append,
        on_transcript=transcripts.append,
        clock=lambda: now[0],
        async_workers=False,
    )

    # 1. speaking -> toggle_listening stops TTS immediately & returns to idle WITHOUT opening mic
    assert ctrl.speak("Hablando respuesta larga.") is True
    assert ctrl.is_speaking is True
    assert ctrl.toggle_listening() == "stopped_speaking"
    assert ctrl.is_speaking is False
    assert ctrl.is_listening is False
    assert capture.started is False
    assert states[-1] == "idle"

    # 2. idle -> listening; pressing again BEFORE speech cancels to idle with ZERO STT calls
    assert ctrl.toggle_listening() == "listening"
    assert ctrl.is_listening is True
    assert ctrl.toggle_listening() == "cancelled"
    assert ctrl.is_listening is False
    assert stt.calls == []
    assert states[-1] == "idle"

    # 3. idle -> listening; after real speech detected, pressing cuts & sends immediately
    assert ctrl.toggle_listening() == "listening"
    for _ in range(8):
        now[0] += 0.05
        capture.emit_mic_level(AudioLevelFrame(rms=0.02))
    for _ in range(5):
        now[0] += 0.06
        capture.emit_mic_level(AudioLevelFrame(rms=0.50))
    assert ctrl.speech_detected is True
    assert ctrl.toggle_listening() == "transcribing"
    assert ctrl.is_listening is False
    assert len(stt.calls) == 1
    assert transcripts == ["Envío manual"]

    # 4. Normal playback finish keeps strict half-duplex (mic stays closed) and returns to idle
    assert ctrl.speak("Listo.") is True
    assert ctrl.is_speaking is True
    assert capture.started is False
    playback.finish_now()
    assert ctrl.is_speaking is False
    assert ctrl.is_listening is False
    assert capture.started is False
    assert states[-1] == "idle"


def test_sanitizer_spanish_prosody_times_and_abbreviations() -> None:
    sample = (
        "Tienes junta a las 09:00 y otra a las 20:30 hrs.\n"
        "Comida a las 12:00 | duración aprox. 45 min y 2 hrs, p. ej. 1 min de pausa, etc."
    )
    cleaned = sanitize_for_speech(sample)
    assert "nueve de la mañana" in cleaned
    assert "ocho y media de la noche" in cleaned
    assert "doce del día" in cleaned
    assert "45 minutos" in cleaned
    assert "2 horas" in cleaned
    assert "1 minuto" in cleaned
    assert "por ejemplo" in cleaned
    assert "aproximadamente" in cleaned
    assert "etcétera" in cleaned
    assert "09:00" not in cleaned
    assert "20:30" not in cleaned
    assert "12:00" not in cleaned
    assert "|" not in cleaned


def test_edge_tts_rate_and_pitch_validation_and_env_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert validate_tts_rate(None) == "+0%"
    assert validate_tts_rate("+8%") == "+8%"
    assert validate_tts_rate("-15%") == "-15%"
    assert validate_tts_pitch(None) == "+0Hz"
    assert validate_tts_pitch("+5Hz") == "+5Hz"
    assert validate_tts_pitch("-10Hz") == "-10Hz"

    for bad_rate in ("8%", "fast", "+200%", "-60%", '"+5%"/><break/>', "+5%\nmal"):
        with pytest.raises(ValueError):
            validate_tts_rate(bad_rate)

    for bad_pitch in ("5Hz", "+0hz", "+150Hz", "-120Hz", '"+0Hz"/><evil/>'):
        with pytest.raises(ValueError):
            validate_tts_pitch(bad_pitch)

    monkeypatch.setenv("VOICE_TTS_RATE", "+8%")
    monkeypatch.setenv("VOICE_TTS_PITCH", "-4Hz")
    provider = EdgeTTSProvider()
    assert provider.rate == "+8%"
    assert provider.pitch == "-4Hz"


def test_vad_speaking_immediately_at_t0_does_not_poison_floor_or_lose_start() -> None:
    now = [50.0]
    initial_pcm = _generate_sine_pcm16(440.0, duration_s=0.4, sample_rate=16000)
    capture = _FakeCaptureBackend(available=True, pcm_bytes=initial_pcm)
    stt = _FakeSTT("Oye recuerda comprar café hoy")
    transcripts: list[str] = []
    logs: list[str] = []

    ctrl = VoiceSessionController(
        stt_provider=stt,
        tts_provider=_FakeTTS(),
        capture_backend=capture,
        playback_backend=_FakePlaybackBackend(available=True),
        on_transcript=transcripts.append,
        log_fn=logs.append,
        vad_config=VadConfig(),
        clock=lambda: now[0],
        async_workers=False,
    )

    assert ctrl.start_listening() is True
    # User speaks at normal conversational volume (0.28) from t=0 during the 300 ms calibration window!
    for _ in range(9):
        now[0] += 0.04
        capture.emit_mic_level(AudioLevelFrame(rms=0.28, low=0.24, mid=0.26, high=0.15))

    # Anti-poisoning cap prevents noise_floor from rising to 0.28 -> start_thr stays <= 0.20
    assert ctrl.vad_noise_floor <= ctrl.vad_config.max_noise_floor
    assert ctrl.vad_start_threshold <= 0.20 + 1e-6
    assert ctrl.vad_end_threshold < ctrl.vad_start_threshold
    # Replay of calibration frames immediately recognized speech starting at t=0
    assert ctrl.speech_detected is True
    assert ctrl.is_listening is True

    # Soft trailing syllables (rms=0.14 > end_thr=0.11, even though < start_thr=0.20) keep recording alive!
    for _ in range(15):
        now[0] += 0.10
        capture.emit_mic_level(AudioLevelFrame(rms=0.14))
    assert ctrl.is_listening is True
    assert stt.calls == []

    # Final silence >= 1.8 s closes cleanly and delivers the full buffer captured since t=0
    for _ in range(20):
        now[0] += 0.10
        capture.emit_mic_level(AudioLevelFrame(rms=0.02))

    assert ctrl.is_listening is False
    assert len(stt.calls) == 1
    assert stt.calls[0].pcm_bytes == initial_pcm
    assert transcripts == ["Oye recuerda comprar café hoy"]


def test_vad_realistic_spanish_phrase_with_valleys_pause_and_single_frame_hangover_reset() -> None:
    now = [200.0]
    capture = _FakeCaptureBackend(available=True)
    stt = _FakeSTT("Agéndame una junta mañana por la tarde con el equipo")
    transcripts: list[str] = []
    logs: list[str] = []

    ctrl = VoiceSessionController(
        stt_provider=stt,
        tts_provider=_FakeTTS(),
        capture_backend=capture,
        playback_backend=_FakePlaybackBackend(available=True),
        on_transcript=transcripts.append,
        log_fn=logs.append,
        vad_config=VadConfig(),
        clock=lambda: now[0],
        async_workers=False,
    )

    def _emit(dt_s: float, rms: float, steps: int = 1) -> None:
        inc = dt_s / steps
        for _ in range(steps):
            now[0] += inc
            capture.emit_mic_level(AudioLevelFrame(rms=rms))

    assert ctrl.start_listening() is True
    # Quiet ambient calibration (~320 ms, floor=0.02 -> start_thr=0.08, end_thr=0.04)
    _emit(0.32, 0.02, steps=8)
    assert ctrl.vad_start_threshold == pytest.approx(0.08)
    assert ctrl.vad_end_threshold == pytest.approx(0.04)

    # 1. Strong first half of phrase
    _emit(0.30, 0.48, steps=6)
    assert ctrl.speech_detected is True

    # 2. Soft valley strictly between end_thr (0.04) and start_thr (0.08) -> MUST keep listening
    _emit(1.20, 0.06, steps=12)
    assert ctrl.is_listening is True
    assert stt.calls == []

    # 3. Mid-sentence pause of 1.1 s (< 1.8 s) -> MUST NOT cut
    _emit(1.10, 0.015, steps=11)
    assert ctrl.is_listening is True
    assert stt.calls == []

    # 4. A SINGLE frame above end_thr (0.055) immediately resets silence counter to 0!
    _emit(0.05, 0.055, steps=1)
    assert ctrl.is_listening is True

    # Another 1.1 s pause right after that single frame MUST STILL NOT cut (proves reset to 0!)
    _emit(1.10, 0.015, steps=11)
    assert ctrl.is_listening is True
    assert stt.calls == []

    # 5. Second half of sentence
    _emit(0.45, 0.42, steps=9)
    assert ctrl.is_listening is True

    # 6. Final silence >= 1.8 s sends complete phrase
    _emit(1.95, 0.015, steps=20)
    assert ctrl.is_listening is False
    assert len(stt.calls) == 1
    assert transcripts == ["Agéndame una junta mañana por la tarde con el equipo"]

    # 7. Multi-window peak RMS preserves speech inside a 48 kHz chunk even if trailing 5 ms is silent
    voice_head = _generate_sine_pcm16(350.0, duration_s=0.04, sample_rate=48000, amplitude=0.35)
    silent_tail = b"\x00\x00" * int(48000 * 0.02)
    chunk_48k = voice_head + silent_tail
    tail_only = analyze_pcm16_frame(chunk_48k[-512:], sample_rate=48000, channels=1)
    assert tail_only.rms == 0.0
    assert _pcm16_peak_compressed_rms(chunk_48k) > 0.35


def test_vad_telemetry_log_format_security_and_env_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import re

    monkeypatch.setenv("VOICE_VAD_SILENCE_MS", "2100")
    monkeypatch.setenv("VOICE_VAD_NO_SPEECH_MS", "7000")
    env_cfg = VadConfig.from_env()
    assert env_cfg.silence_timeout_ms == pytest.approx(2100.0)
    assert env_cfg.no_speech_timeout_ms == pytest.approx(7000.0)

    now = [300.0]
    capture = _FakeCaptureBackend(available=True)
    stt = _FakeSTT("Secreto OTP 918273 texto privado")
    logs: list[str] = []

    ctrl = VoiceSessionController(
        stt_provider=stt,
        tts_provider=_FakeTTS(),
        capture_backend=capture,
        playback_backend=_FakePlaybackBackend(available=True),
        log_fn=logs.append,
        clock=lambda: now[0],
        async_workers=False,
    )
    assert ctrl.vad_config.silence_timeout_ms == pytest.approx(2100.0)
    assert ctrl.vad_config.no_speech_timeout_ms == pytest.approx(7000.0)

    # Trigger silence auto-stop and verify exact [vad] telemetry line with zero sensitive content
    assert ctrl.start_listening() is True
    for _ in range(8):
        now[0] += 0.04
        capture.emit_mic_level(AudioLevelFrame(rms=0.02))
    for _ in range(6):
        now[0] += 0.05
        capture.emit_mic_level(AudioLevelFrame(rms=0.50))
    for _ in range(23):
        now[0] += 0.10
        capture.emit_mic_level(AudioLevelFrame(rms=0.01))

    assert ctrl.is_listening is False
    vad_lines = [line for line in logs if line.startswith("[vad]")]
    assert len(vad_lines) == 1
    vad_line = vad_lines[0]
    assert re.fullmatch(
        r"\[vad\] floor=\d+\.\d{3} start_thr=\d+\.\d{3} end_thr=\d+\.\d{3} "
        r"peak=\d+\.\d{3} dur_ms=\d+ speech_ms=\d+ reason=(silence|no_speech|manual|max_cap)",
        vad_line,
    ), f"Unexpected [vad] format: {vad_line}"
    assert "reason=silence" in vad_line
    assert "918273" not in vad_line
    assert "Secreto" not in vad_line
    assert "privado" not in vad_line

    # Verify manual reason too
    logs.clear()
    assert ctrl.start_listening() is True
    now[0] += 0.2
    assert ctrl.toggle_listening() == "cancelled"
    assert any(line.startswith("[vad]") and "reason=manual" in line for line in logs)



