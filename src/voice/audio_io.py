from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import Literal, Protocol

from src.voice.interfaces import (
    ZERO_AUDIO_LEVEL,
    AudioBuffer,
    AudioLevelFrame,
    SpeechPlaybackEvent,
    STTProvider,
    TTSProvider,
    analyze_pcm16_frame,
)
from src.voice.sanitizer import sanitize_for_speech

VoiceStateName = Literal["idle", "listening", "speaking"]


class AudioCaptureBackend(Protocol):
    """Push-to-talk microphone capture backend (pure RAM, no disk persistence)."""

    def is_available(self) -> bool: ...

    def start(
        self,
        *,
        on_level: Callable[[AudioLevelFrame], None],
        sample_rate: int = 16000,
    ) -> None: ...

    def stop(self) -> AudioBuffer: ...


class AudioPlaybackBackend(Protocol):
    """PCM audio output backend synchronized with real-time AudioLevelFrame callbacks."""

    def is_available(self) -> bool: ...

    def start_playback(
        self,
        audio: AudioBuffer,
        *,
        on_level: Callable[[AudioLevelFrame], None],
        on_finished: Callable[[], None],
        on_error: Callable[[str], None],
    ) -> None: ...

    def stop(self) -> None: ...


class VoiceSessionController:
    """Half-duplex push-to-talk + TTS session controller with clean barge-in.

    Invariants:
    - Microphone is ONLY open while push-to-talk is active (`listening`).
    - Strict half-duplex: microphone capture never runs while `speaking`.
    - Barge-in: starting push-to-talk while `speaking` stops TTS immediately and enters `listening`.
    - Zero `.wav` files persisted to disk; all audio remains strictly in RAM.
    - Graceful degradation when microphone, permissions, or audio output are unavailable.
    """

    def __init__(
        self,
        *,
        stt_provider: STTProvider,
        tts_provider: TTSProvider,
        capture_backend: AudioCaptureBackend,
        playback_backend: AudioPlaybackBackend,
        locale: str = "es",
        on_state_change: Callable[[VoiceStateName], None] | None = None,
        on_audio_level: Callable[[AudioLevelFrame], None] | None = None,
        on_transcript: Callable[[str], None] | None = None,
        on_playback_event: Callable[[SpeechPlaybackEvent], None] | None = None,
        on_error: Callable[[str], None] | None = None,
        async_workers: bool = True,
    ) -> None:
        self.stt_provider = stt_provider
        self.tts_provider = tts_provider
        self.capture_backend = capture_backend
        self.playback_backend = playback_backend
        self.locale = locale
        self._on_state_change = on_state_change
        self._on_audio_level = on_audio_level
        self._on_transcript = on_transcript
        self._on_playback_event = on_playback_event
        self._on_error = on_error
        self._async_workers = bool(async_workers)

        self._lock = threading.Lock()
        self._is_listening: bool = False
        self._is_speaking: bool = False
        self._muted: bool = False
        self._playback_gen: int = 0
        self._closed: bool = False

    @property
    def is_listening(self) -> bool:
        with self._lock:
            return self._is_listening

    @property
    def is_speaking(self) -> bool:
        with self._lock:
            return self._is_speaking

    @property
    def is_muted(self) -> bool:
        with self._lock:
            return self._muted

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop_speaking()

    def _emit_state(self, state: VoiceStateName) -> None:
        if self._on_state_change is not None:
            try:
                self._on_state_change(state)
            except Exception:
                pass

    def _emit_level(self, frame: AudioLevelFrame) -> None:
        if self._on_audio_level is not None:
            try:
                self._on_audio_level(frame)
            except Exception:
                pass

    def _emit_playback(self, event: SpeechPlaybackEvent) -> None:
        if self._on_playback_event is not None:
            try:
                self._on_playback_event(event)
            except Exception:
                pass

    def _emit_error(self, message: str) -> None:
        if self._on_error is not None:
            try:
                self._on_error(message)
            except Exception:
                pass

    def stop_speaking(self, *, emit_idle: bool = True) -> bool:
        """Immediately halt active or synthesizing TTS playback (used by Mute & barge-in)."""
        with self._lock:
            was_speaking = self._is_speaking
            self._playback_gen += 1
            self._is_speaking = False

        try:
            self.playback_backend.stop()
        except Exception:
            pass

        if was_speaking:
            self._emit_level(ZERO_AUDIO_LEVEL)
            self._emit_playback(SpeechPlaybackEvent(kind="stopped"))
            if emit_idle:
                self._emit_state("idle")
        return was_speaking

    def start_listening(self) -> bool:
        """Open push-to-talk microphone capture; performs clean barge-in if currently speaking."""
        with self._lock:
            if self._closed:
                return False
            if self._is_listening:
                return True
            currently_speaking = self._is_speaking

        # Clean barge-in: stop TTS immediately before opening microphone (strict half-duplex)
        if currently_speaking:
            self.stop_speaking(emit_idle=False)

        if not self.capture_backend.is_available():
            self._emit_error(
                "No se detectó un micrófono disponible. Puedes seguir escribiendo normalmente."
            )
            self._emit_state("idle")
            return False

        def _handle_mic_level(frame: AudioLevelFrame) -> None:
            with self._lock:
                # Strict half-duplex guard: drop stray mic callbacks if not actively listening
                if not self._is_listening or self._is_speaking:
                    return
            self._emit_level(frame)

        try:
            self.capture_backend.start(on_level=_handle_mic_level, sample_rate=16000)
        except Exception as exc:
            self._emit_error(f"No se pudo activar el micrófono ({exc}). Regresando a reposo.")
            self._emit_state("idle")
            return False

        with self._lock:
            self._is_listening = True
        self._emit_state("listening")
        return True

    def stop_listening_and_transcribe(self) -> bool:
        """Close push-to-talk microphone and transcribe captured in-memory PCM audio."""
        with self._lock:
            if not self._is_listening:
                return False
            self._is_listening = False

        try:
            audio = self.capture_backend.stop()
        except Exception as exc:
            self._emit_level(ZERO_AUDIO_LEVEL)
            self._emit_error(f"Error al detener el micrófono: {exc}")
            self._emit_state("idle")
            return False

        self._emit_level(ZERO_AUDIO_LEVEL)
        self._emit_state("idle")

        if not audio.pcm_bytes:
            return False

        def _run_stt() -> None:
            try:
                transcript = self.stt_provider.transcribe(audio, locale=self.locale).strip()
            except Exception as exc:
                self._emit_error(f"No se pudo transcribir el audio: {exc}")
                self._emit_state("idle")
                return

            if not transcript:
                self._emit_error("No se detectó voz clara en la grabación.")
                return

            if self._on_transcript is not None:
                try:
                    self._on_transcript(transcript)
                except Exception as exc:
                    self._emit_error(f"Error al procesar la transcripción: {exc}")

        if self._async_workers:
            threading.Thread(target=_run_stt, name="voice-stt-worker", daemon=True).start()
        else:
            _run_stt()
        return True

    def toggle_listening(self) -> str:
        """Toggle push-to-talk capture (barge-in if speaking; transcribe if listening)."""
        if self.is_listening:
            self.stop_listening_and_transcribe()
            return "transcribing"
        ok = self.start_listening()
        return "listening" if ok else "error"

    def speak(self, raw_text: str, *, force: bool = False) -> bool:
        """Sanitize and speak text via TTS while enforcing strict half-duplex."""
        with self._lock:
            if self._closed:
                return False
            if self._muted and not force:
                return False
            if self._is_listening:
                # Strict half-duplex: never play TTS over an active mic capture
                return False

        clean_text = sanitize_for_speech(raw_text)
        if not clean_text:
            return False

        if not self.playback_backend.is_available():
            self._emit_error("No hay dispositivo de salida de audio disponible.")
            self._emit_playback(
                SpeechPlaybackEvent(kind="error", error="Sin salida de audio disponible.")
            )
            return False

        # Cancel any prior playback cleanly before starting new one
        self.stop_speaking(emit_idle=False)

        with self._lock:
            if self._closed or self._is_listening or (self._muted and not force):
                return False
            self._playback_gen += 1
            my_gen = self._playback_gen
            self._is_speaking = True

        self._emit_state("speaking")
        self._emit_playback(SpeechPlaybackEvent(kind="started", text=clean_text))

        def _synth_and_play() -> None:
            try:
                audio = self.tts_provider.synthesize(clean_text)
            except Exception as exc:
                with self._lock:
                    if my_gen != self._playback_gen:
                        return
                    self._is_speaking = False
                self._emit_level(ZERO_AUDIO_LEVEL)
                self._emit_playback(SpeechPlaybackEvent(kind="error", error=str(exc)))
                self._emit_error(f"No se pudo sintetizar voz: {exc}")
                self._emit_state("idle")
                return

            with self._lock:
                if my_gen != self._playback_gen or self._closed or self._is_listening:
                    return

            provider_used = getattr(
                self.tts_provider,
                "last_provider_used",
                getattr(self.tts_provider, "provider_name", "tts"),
            )

            def _on_play_level(frame: AudioLevelFrame) -> None:
                with self._lock:
                    if my_gen != self._playback_gen or not self._is_speaking:
                        return
                self._emit_level(frame)
                self._emit_playback(
                    SpeechPlaybackEvent(kind="level", provider=provider_used, level=frame)
                )

            def _on_play_finished() -> None:
                with self._lock:
                    if my_gen != self._playback_gen:
                        return
                    self._is_speaking = False
                self._emit_level(ZERO_AUDIO_LEVEL)
                self._emit_playback(SpeechPlaybackEvent(kind="finished", provider=provider_used))
                self._emit_state("idle")

            def _on_play_error(err: str) -> None:
                with self._lock:
                    if my_gen != self._playback_gen:
                        return
                    self._is_speaking = False
                self._emit_level(ZERO_AUDIO_LEVEL)
                self._emit_playback(
                    SpeechPlaybackEvent(kind="error", provider=provider_used, error=err)
                )
                self._emit_error(f"Error de reproducción de audio: {err}")
                self._emit_state("idle")

            try:
                self.playback_backend.start_playback(
                    audio,
                    on_level=_on_play_level,
                    on_finished=_on_play_finished,
                    on_error=_on_play_error,
                )
            except Exception as exc:
                _on_play_error(str(exc))

        if self._async_workers:
            threading.Thread(target=_synth_and_play, name="voice-tts-worker", daemon=True).start()
        else:
            _synth_and_play()
        return True

    def shutdown(self) -> None:
        """Stop microphone and playback cleanly on app exit."""
        with self._lock:
            self._closed = True
            was_listening = self._is_listening
            self._is_listening = False
            self._is_speaking = False
            self._playback_gen += 1

        if was_listening:
            try:
                self.capture_backend.stop()
            except Exception:
                pass
        try:
            self.playback_backend.stop()
        except Exception:
            pass
        self._emit_level(ZERO_AUDIO_LEVEL)


def create_qt_audio_backends(parent: object | None = None) -> tuple[AudioCaptureBackend, AudioPlaybackBackend]:
    """Lazily instantiate PySide6.QtMultimedia capture and playback backends.

    Kept inside a factory so non-UI modules and headless tests never require Qt imports.
    """
    from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
    from PySide6.QtMultimedia import QAudioFormat, QAudioSink, QAudioSource, QMediaDevices

    class _QtAudioCaptureBackend(QObject):
        def __init__(self, qparent: QObject | None = None) -> None:
            super().__init__(qparent)
            self._source: QAudioSource | None = None
            self._io: object | None = None
            self._buffer = bytearray()
            self._sample_rate = 16000
            self._on_level: Callable[[AudioLevelFrame], None] | None = None

        def is_available(self) -> bool:
            try:
                device = QMediaDevices.defaultAudioInput()
                return not device.isNull()
            except Exception:
                return False

        def start(
            self,
            *,
            on_level: Callable[[AudioLevelFrame], None],
            sample_rate: int = 16000,
        ) -> None:
            self.stop()
            device = QMediaDevices.defaultAudioInput()
            if device.isNull():
                raise RuntimeError("No hay dispositivo de entrada de audio predeterminado.")

            fmt = QAudioFormat()
            fmt.setSampleRate(int(sample_rate))
            fmt.setChannelCount(1)
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if not device.isFormatSupported(fmt):
                fmt = device.preferredFormat()
                fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)
                fmt.setChannelCount(1)

            self._sample_rate = int(fmt.sampleRate())
            self._buffer = bytearray()
            self._on_level = on_level

            source = QAudioSource(device, fmt, self)
            io_dev = source.start()
            if io_dev is None:
                raise RuntimeError("No se pudo iniciar la captura de audio (verifica permisos).")

            io_dev.readyRead.connect(self._on_ready_read)
            self._source = source
            self._io = io_dev

        def _on_ready_read(self) -> None:
            if self._io is None:
                return
            data = bytes(self._io.readAll())  # type: ignore[attr-defined]
            if not data:
                return
            self._buffer.extend(data)
            if self._on_level is not None:
                frame = analyze_pcm16_frame(data, sample_rate=self._sample_rate, channels=1)
                self._on_level(frame)

        def stop(self) -> AudioBuffer:
            if self._io is not None:
                try:
                    self._io.readyRead.disconnect(self._on_ready_read)  # type: ignore[attr-defined]
                except Exception:
                    pass
                try:
                    tail = bytes(self._io.readAll())  # type: ignore[attr-defined]
                    if tail:
                        self._buffer.extend(tail)
                except Exception:
                    pass
            if self._source is not None:
                try:
                    self._source.stop()
                except Exception:
                    pass
                self._source.deleteLater()
            self._source = None
            self._io = None
            self._on_level = None

            pcm = bytes(self._buffer)
            self._buffer.clear()
            return AudioBuffer(
                pcm_bytes=pcm,
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
            )

    class _QtAudioPlaybackBackend(QObject):
        _request_start = Signal(object, object, object, object)
        _request_stop = Signal()

        def __init__(self, qparent: QObject | None = None) -> None:
            super().__init__(qparent)
            self._sink: QAudioSink | None = None
            self._io: object | None = None
            self._pcm: bytes = b""
            self._offset: int = 0
            self._sample_rate: int = 24000
            self._channels: int = 1
            self._chunk_bytes: int = 1200
            self._on_level: Callable[[AudioLevelFrame], None] | None = None
            self._on_finished: Callable[[], None] | None = None
            self._on_error: Callable[[str], None] | None = None
            self._drain_deadline: float | None = None

            self._pump_timer = QTimer(self)
            self._pump_timer.setInterval(25)
            self._pump_timer.timeout.connect(self._pump_chunk)

            self._request_start.connect(
                self._start_on_qt_thread,
                Qt.ConnectionType.QueuedConnection,
            )
            self._request_stop.connect(
                self._stop_on_qt_thread,
                Qt.ConnectionType.QueuedConnection,
            )

        def is_available(self) -> bool:
            try:
                device = QMediaDevices.defaultAudioOutput()
                return not device.isNull()
            except Exception:
                return False

        def start_playback(
            self,
            audio: AudioBuffer,
            *,
            on_level: Callable[[AudioLevelFrame], None],
            on_finished: Callable[[], None],
            on_error: Callable[[str], None],
        ) -> None:
            self._request_start.emit(audio, on_level, on_finished, on_error)

        def stop(self) -> None:
            if QThread.currentThread() is self.thread():
                self._stop_on_qt_thread()
            else:
                self._request_stop.emit()

        def _start_on_qt_thread(
            self,
            audio: AudioBuffer,
            on_level: Callable[[AudioLevelFrame], None],
            on_finished: Callable[[], None],
            on_error: Callable[[str], None],
        ) -> None:
            self._stop_on_qt_thread()
            if not audio.pcm_bytes:
                on_finished()
                return

            device = QMediaDevices.defaultAudioOutput()
            if device.isNull():
                on_error("No hay dispositivo de salida de audio predeterminado.")
                return

            fmt = QAudioFormat()
            fmt.setSampleRate(int(audio.sample_rate))
            fmt.setChannelCount(int(audio.channels))
            fmt.setSampleFormat(QAudioFormat.SampleFormat.Int16)

            sink = QAudioSink(device, fmt, self)
            io_dev = sink.start()
            if io_dev is None:
                sink.deleteLater()
                on_error("No se pudo iniciar la salida de audio.")
                return

            self._sink = sink
            self._io = io_dev
            self._pcm = audio.pcm_bytes
            self._offset = 0
            self._sample_rate = int(audio.sample_rate)
            self._channels = int(audio.channels)
            bytes_per_frame = max(2, self._channels * 2)
            self._chunk_bytes = max(
                bytes_per_frame,
                int(self._sample_rate * 0.025) * bytes_per_frame,
            )
            self._on_level = on_level
            self._on_finished = on_finished
            self._on_error = on_error
            self._drain_deadline = None

            self._pump_timer.start()
            self._pump_chunk()

        def _pump_chunk(self) -> None:
            if self._sink is None or self._io is None:
                self._pump_timer.stop()
                return

            if self._offset < len(self._pcm):
                free = int(self._sink.bytesFree())
                if free >= 2:
                    take = min(self._chunk_bytes, free - (free % 2), len(self._pcm) - self._offset)
                    if take >= 2:
                        chunk = self._pcm[self._offset : self._offset + take]
                        written = int(self._io.write(chunk))  # type: ignore[attr-defined]
                        if written > 0:
                            self._offset += written
                            if self._on_level is not None:
                                frame = analyze_pcm16_frame(
                                    chunk[:written],
                                    sample_rate=self._sample_rate,
                                    channels=self._channels,
                                )
                                self._on_level(frame)
                return

            # All PCM bytes written; wait briefly for hardware buffer drain before finishing
            if self._drain_deadline is None:
                self._drain_deadline = time.monotonic() + 0.18
            if time.monotonic() >= self._drain_deadline:
                finished_cb = self._on_finished
                self._stop_on_qt_thread()
                if finished_cb is not None:
                    finished_cb()

        def _stop_on_qt_thread(self) -> None:
            self._pump_timer.stop()
            if self._sink is not None:
                try:
                    self._sink.stop()
                except Exception:
                    pass
                self._sink.deleteLater()
            self._sink = None
            self._io = None
            self._pcm = b""
            self._offset = 0
            self._on_level = None
            self._on_finished = None
            self._on_error = None
            self._drain_deadline = None

    qparent = parent if isinstance(parent, QObject) else None
    return _QtAudioCaptureBackend(qparent), _QtAudioPlaybackBackend(qparent)
