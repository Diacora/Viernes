from __future__ import annotations

import array
import math
import os
import sys
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from src.voice.interfaces import (
    ZERO_AUDIO_LEVEL,
    AudioBuffer,
    AudioLevelFrame,
    SpeechPlaybackEvent,
    STTProvider,
    TTSProvider,
    adapt_pcm16_buffer,
    analyze_pcm16_frame,
)
from src.voice.sanitizer import chunk_sentences, sanitize_for_speech
from src.voice.tts import short_provider_tag

VoiceStateName = Literal["idle", "listening", "speaking"]

TARGET_PLAYBACK_BUFFER_MS = 350

DEFAULT_VAD_SILENCE_MS = 1800.0
DEFAULT_VAD_NO_SPEECH_MS = 6000.0
DEFAULT_VAD_MAX_RECORD_MS = 28000.0

VadStopReason = Literal["silence", "no_speech", "manual", "max_cap"]


def _parse_env_ms(name: str, default: float, *, min_ms: float, max_ms: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    if value < min_ms:
        return min_ms
    if value > max_ms:
        return max_ms
    return value


@dataclass(frozen=True)
class VadConfig:
    """Adaptive hysteresis Voice Activity Detection (VAD) tuning parameters."""

    enabled: bool = True
    calibration_ms: float = 300.0
    max_noise_floor: float = 0.10
    min_start_rms: float = 0.08
    min_end_rms: float = 0.04
    start_factor: float = 2.0
    end_factor: float = 1.35
    end_threshold_ratio: float = 0.55
    max_start_rms: float = 0.55
    speech_onset_ms: float = 140.0
    silence_timeout_ms: float = DEFAULT_VAD_SILENCE_MS
    no_speech_timeout_ms: float = DEFAULT_VAD_NO_SPEECH_MS
    max_record_ms: float = DEFAULT_VAD_MAX_RECORD_MS

    @classmethod
    def from_env(cls) -> VadConfig:
        """Build VadConfig respecting VOICE_VAD_SILENCE_MS and VOICE_VAD_NO_SPEECH_MS."""
        return cls(
            silence_timeout_ms=_parse_env_ms(
                "VOICE_VAD_SILENCE_MS",
                DEFAULT_VAD_SILENCE_MS,
                min_ms=400.0,
                max_ms=10000.0,
            ),
            no_speech_timeout_ms=_parse_env_ms(
                "VOICE_VAD_NO_SPEECH_MS",
                DEFAULT_VAD_NO_SPEECH_MS,
                min_ms=1000.0,
                max_ms=30000.0,
            ),
        )


def _default_voice_log(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _pcm16_peak_compressed_rms(pcm16_bytes: bytes, *, window_bytes: int = 512) -> float:
    """Compute peak perceptual RMS across sub-windows of a PCM16 chunk so long WASAPI
    reads (e.g. 40-100 ms at 48 kHz) never miss voice energy before the trailing 5 ms."""
    usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
    if usable < 2:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm16_bytes[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    n = len(samples)
    step = max(64, window_bytes // 2)
    peak_raw = 0.0
    for offset in range(0, n, step):
        seg = samples[offset : offset + step]
        if not seg:
            continue
        mean_sq = sum(s * s for s in seg) / float(len(seg))
        raw_rms = math.sqrt(mean_sq) / 32768.0
        if raw_rms > peak_raw:
            peak_raw = raw_rms
    if peak_raw < 0.002:
        return 0.0
    scaled = peak_raw * 3.2
    val = scaled / (1.0 + scaled * 0.65)
    return 1.0 if val > 1.0 else (0.0 if val < 0.0 else val)


def _pcm16_to_float32_bytes(pcm16_bytes: bytes) -> bytes:
    """Convert signed 16-bit LE PCM bytes to IEEE 32-bit float bytes in RAM."""
    usable = len(pcm16_bytes) - (len(pcm16_bytes) % 2)
    if usable <= 0:
        return b""
    samples = array.array("h")
    samples.frombytes(pcm16_bytes[:usable])
    if sys.byteorder != "little":
        samples.byteswap()
    floats = array.array("f", (sample / 32768.0 for sample in samples))
    if sys.byteorder != "little":
        floats.byteswap()
    return floats.tobytes()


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
    """Half-duplex push-to-talk + pipelined sentence-chunked TTS session controller.

    Invariants:
    - Microphone is ONLY open while push-to-talk is active (`listening`).
    - Strict half-duplex: microphone capture never runs while `speaking`.
    - Barge-in: starting push-to-talk while `speaking` stops TTS immediately and enters `listening`.
    - Pipelined sentence chunking: starts speaking chunk 0 while chunks 1..N synthesize.
    - Zero `.wav`/`.mp3` files persisted to disk; all audio remains strictly in RAM.
    - Telemetry logs never contain user transcripts, assistant prose, secrets, or OTPs.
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
        log_fn: Callable[[str], None] | None = None,
        vad_config: VadConfig | None = None,
        clock: Callable[[], float] | None = None,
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
        self._log_fn = log_fn if log_fn is not None else _default_voice_log
        self.vad_config: VadConfig = (
            vad_config if vad_config is not None else VadConfig.from_env()
        )
        self._clock: Callable[[], float] = clock if clock is not None else time.monotonic
        self._async_workers = bool(async_workers)

        self._lock = threading.Lock()
        self._is_listening: bool = False
        self._is_speaking: bool = False
        self._muted: bool = False
        self._playback_gen: int = 0
        self._listen_gen: int = 0
        self._closed: bool = False
        self._last_stt_ms: int | None = None
        self._last_tts_first_chunk_ms: int | None = None
        self._last_tts_total_ms: int | None = None

        # Adaptive hysteresis VAD state (reset on every start_listening)
        self._vad_start_ts: float = 0.0
        self._vad_last_frame_ts: float = 0.0
        self._vad_calibration_frames: list[tuple[float, float]] = []
        self._vad_calibrated: bool = False
        self._vad_noise_floor: float = 0.0
        self._vad_start_threshold: float = self.vad_config.min_start_rms
        self._vad_end_threshold: float = self.vad_config.min_end_rms
        self._vad_peak_rms: float = 0.0
        self._vad_speech_ms: float = 0.0
        self._vad_pending_onset_ms: float = 0.0
        self._vad_speech_detected: bool = False
        self._vad_onset_start_ts: float | None = None
        self._vad_silence_start_ts: float | None = None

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

    @property
    def last_stt_ms(self) -> int | None:
        with self._lock:
            return self._last_stt_ms

    @property
    def last_tts_first_chunk_ms(self) -> int | None:
        with self._lock:
            return self._last_tts_first_chunk_ms

    @property
    def last_tts_total_ms(self) -> int | None:
        with self._lock:
            return self._last_tts_total_ms

    @property
    def speech_detected(self) -> bool:
        with self._lock:
            return self._vad_speech_detected

    @property
    def vad_threshold(self) -> float:
        with self._lock:
            return self._vad_start_threshold

    @property
    def vad_start_threshold(self) -> float:
        with self._lock:
            return self._vad_start_threshold

    @property
    def vad_end_threshold(self) -> float:
        with self._lock:
            return self._vad_end_threshold

    @property
    def vad_noise_floor(self) -> float:
        with self._lock:
            return self._vad_noise_floor

    def set_muted(self, muted: bool) -> None:
        with self._lock:
            self._muted = bool(muted)
        if muted:
            self.stop_speaking()

    def _log_telemetry(self, line: str) -> None:
        try:
            self._log_fn(line)
        except Exception:
            pass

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
        """Immediately halt active or pipelined TTS playback (used by Mute & barge-in)."""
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

    def _reset_vad_locked(self, now: float) -> None:
        self._vad_start_ts = now
        self._vad_last_frame_ts = now
        self._vad_calibration_frames = []
        self._vad_calibrated = False
        self._vad_noise_floor = 0.0
        self._vad_start_threshold = self.vad_config.min_start_rms
        self._vad_end_threshold = min(
            self.vad_config.min_end_rms,
            self.vad_config.min_start_rms * 0.85,
        )
        self._vad_peak_rms = 0.0
        self._vad_speech_ms = 0.0
        self._vad_pending_onset_ms = 0.0
        self._vad_speech_detected = False
        self._vad_onset_start_ts = None
        self._vad_silence_start_ts = None

    def _compute_vad_thresholds(self, floor: float) -> tuple[float, float]:
        cfg = self.vad_config
        start_thr = min(
            cfg.max_start_rms,
            max(cfg.min_start_rms, floor * cfg.start_factor),
        )
        end_candidate = min(
            start_thr * cfg.end_threshold_ratio,
            floor * cfg.end_factor,
        )
        end_thr = max(cfg.min_end_rms, end_candidate)
        # Strictly guarantee hysteresis: end_thr < start_thr
        if end_thr >= start_thr:
            end_thr = start_thr * 0.80
        return start_thr, end_thr

    def _apply_vad_frame_locked(self, ts: float, rms: float) -> None:
        """Update speech onset, accumulated speech_ms, and immediate hangover reset."""
        cfg = self.vad_config
        delta_ms = max(0.0, min(250.0, (ts - self._vad_last_frame_ts) * 1000.0))
        self._vad_last_frame_ts = ts
        if rms > self._vad_peak_rms:
            self._vad_peak_rms = rms

        if not self._vad_speech_detected:
            if rms >= self._vad_start_threshold:
                if self._vad_onset_start_ts is None:
                    self._vad_onset_start_ts = ts
                    self._vad_pending_onset_ms = 0.0
                self._vad_pending_onset_ms += delta_ms
                if (ts - self._vad_onset_start_ts) * 1000.0 >= cfg.speech_onset_ms:
                    self._vad_speech_detected = True
                    self._vad_speech_ms += self._vad_pending_onset_ms
                    self._vad_pending_onset_ms = 0.0
                    self._vad_silence_start_ts = None
            else:
                self._vad_onset_start_ts = None
                self._vad_pending_onset_ms = 0.0
            return

        # Once speech_detected == True: ANY single frame >= end_thr immediately resets silence!
        if rms >= self._vad_end_threshold:
            self._vad_silence_start_ts = None
            self._vad_speech_ms += delta_ms
        elif self._vad_silence_start_ts is None:
            self._vad_silence_start_ts = ts

    def _finalize_calibration_locked(self) -> None:
        if self._vad_calibrated:
            return
        self._vad_calibrated = True
        cfg = self.vad_config
        if self._vad_calibration_frames:
            ordered = sorted(rms for _, rms in self._vad_calibration_frames)
            # Low percentile (p20) + upper cap prevents voice-at-t=0 from poisoning noise_floor
            p20_idx = int((len(ordered) - 1) * 0.20)
            raw_floor = ordered[p20_idx]
        else:
            raw_floor = 0.0

        floor = min(cfg.max_noise_floor, max(0.0, raw_floor))
        self._vad_noise_floor = floor
        start_thr, end_thr = self._compute_vad_thresholds(floor)
        self._vad_start_threshold = start_thr
        self._vad_end_threshold = end_thr

        # Replay calibration frames so speech starting immediately at t=0 is detected cleanly
        self._vad_last_frame_ts = self._vad_start_ts
        self._vad_speech_ms = 0.0
        self._vad_pending_onset_ms = 0.0
        self._vad_onset_start_ts = None
        self._vad_silence_start_ts = None
        for ts, rms in self._vad_calibration_frames:
            self._apply_vad_frame_locked(ts, rms)
        self._vad_calibration_frames.clear()

    def _format_vad_log_locked(self, now: float, reason: VadStopReason) -> str:
        dur_ms = int(max(0.0, (now - self._vad_start_ts) * 1000.0))
        speech_ms = int(max(0.0, self._vad_speech_ms))
        return (
            f"[vad] floor={self._vad_noise_floor:.3f} "
            f"start_thr={self._vad_start_threshold:.3f} "
            f"end_thr={self._vad_end_threshold:.3f} "
            f"peak={self._vad_peak_rms:.3f} "
            f"dur_ms={dur_ms} speech_ms={speech_ms} reason={reason}"
        )

    def _evaluate_vad_locked(
        self,
        now: float,
        rms: float | None,
    ) -> tuple[Literal["none", "transcribe", "cancel_no_speech"], VadStopReason | None]:
        """Evaluate adaptive hysteresis VAD under self._lock (pure state transition, no I/O)."""
        cfg = self.vad_config
        if not cfg.enabled or not self._is_listening:
            return "none", None

        if rms is not None and rms > self._vad_peak_rms:
            self._vad_peak_rms = rms

        elapsed_ms = max(0.0, (now - self._vad_start_ts) * 1000.0)

        # Hard cap prevents infinite recording under constant background noise
        if elapsed_ms >= cfg.max_record_ms:
            if not self._vad_calibrated:
                self._finalize_calibration_locked()
            if self._vad_speech_detected:
                return "transcribe", "max_cap"
            return "cancel_no_speech", "max_cap"

        # Phase 1: Ambient noise-floor calibration (~300 ms); all PCM audio from t=0 is preserved
        if not self._vad_calibrated:
            if elapsed_ms < cfg.calibration_ms:
                if rms is not None:
                    self._vad_calibration_frames.append((now, rms))
                return "none", None
            self._finalize_calibration_locked()

        # Apply current frame through hysteresis state machine
        if rms is not None:
            self._apply_vad_frame_locked(now, rms)

        # Phase 2: Waiting for sustained speech onset (~100-180 ms above start_thr)
        if not self._vad_speech_detected:
            if elapsed_ms >= cfg.no_speech_timeout_ms:
                return "cancel_no_speech", "no_speech"
            return "none", None

        # Phase 3: Speech active -> auto-stop after full silence_timeout_ms below end_thr
        if (
            self._vad_silence_start_ts is not None
            and (now - self._vad_silence_start_ts) * 1000.0 >= cfg.silence_timeout_ms
        ):
            return "transcribe", "silence"
        return "none", None

    def _start_vad_watchdog(self, my_listen_gen: int) -> None:
        if not self._async_workers or not self.vad_config.enabled:
            return

        def _watch() -> None:
            while True:
                time.sleep(0.1)
                with self._lock:
                    if (
                        self._closed
                        or not self._is_listening
                        or my_listen_gen != self._listen_gen
                    ):
                        return
                    action, stop_reason = self._evaluate_vad_locked(self._clock(), rms=None)
                if action == "transcribe":
                    self.stop_listening_and_transcribe(reason=stop_reason or "silence")
                    return
                if action == "cancel_no_speech":
                    self.cancel_listening(reason=stop_reason or "no_speech")
                    return

        threading.Thread(target=_watch, name="voice-vad-watchdog", daemon=True).start()

    def start_listening(self) -> bool:
        """Open push-to-talk microphone capture with adaptive VAD; stops TTS if speaking."""
        with self._lock:
            if self._closed:
                return False
            if self._is_listening:
                return True
            currently_speaking = self._is_speaking

        # Clean barge-in when explicitly invoking start_listening while speaking
        if currently_speaking:
            self.stop_speaking(emit_idle=False)

        if not self.capture_backend.is_available():
            self._emit_error(
                "No se detectó un micrófono disponible. Puedes seguir escribiendo normalmente."
            )
            self._emit_state("idle")
            return False

        now = self._clock()
        with self._lock:
            self._listen_gen += 1
            my_listen_gen = self._listen_gen
            self._reset_vad_locked(now)

        def _handle_mic_level(frame: AudioLevelFrame) -> None:
            action: Literal["none", "transcribe", "cancel_no_speech"] = "none"
            stop_reason: VadStopReason | None = None
            with self._lock:
                # Strict half-duplex guard: drop stray mic callbacks if not actively listening
                if (
                    not self._is_listening
                    or self._is_speaking
                    or my_listen_gen != self._listen_gen
                ):
                    return
                action, stop_reason = self._evaluate_vad_locked(self._clock(), frame.rms)

            self._emit_level(frame)
            if action == "transcribe":
                self.stop_listening_and_transcribe(reason=stop_reason or "silence")
            elif action == "cancel_no_speech":
                self.cancel_listening(reason=stop_reason or "no_speech")

        try:
            self.capture_backend.start(on_level=_handle_mic_level, sample_rate=16000)
        except Exception as exc:
            self._emit_error(f"No se pudo activar el micrófono ({exc}). Regresando a reposo.")
            self._emit_state("idle")
            return False

        with self._lock:
            self._is_listening = True
        self._emit_state("listening")
        self._start_vad_watchdog(my_listen_gen)
        return True

    def cancel_listening(self, *, reason: VadStopReason = "manual") -> bool:
        """Abort active capture cleanly and return to idle WITHOUT calling STT."""
        now = self._clock()
        with self._lock:
            if not self._is_listening:
                return False
            if not self._vad_calibrated:
                self._finalize_calibration_locked()
            vad_log = self._format_vad_log_locked(now, reason)
            self._is_listening = False
            self._listen_gen += 1
            self._vad_speech_detected = False

        try:
            self.capture_backend.stop()
        except Exception:
            pass

        self._log_telemetry(vad_log)
        self._emit_level(ZERO_AUDIO_LEVEL)
        self._emit_state("idle")
        return True

    def stop_listening_and_transcribe(self, *, reason: VadStopReason = "manual") -> bool:
        """Close push-to-talk microphone and transcribe captured in-memory PCM audio."""
        now = self._clock()
        with self._lock:
            if not self._is_listening:
                return False
            if not self._vad_calibrated:
                self._finalize_calibration_locked()
            vad_log = self._format_vad_log_locked(now, reason)
            self._is_listening = False
            self._listen_gen += 1

        try:
            audio = self.capture_backend.stop()
        except Exception as exc:
            self._log_telemetry(vad_log)
            self._emit_level(ZERO_AUDIO_LEVEL)
            self._emit_error(f"Error al detener el micrófono: {exc}")
            self._emit_state("idle")
            return False

        self._log_telemetry(vad_log)
        self._emit_level(ZERO_AUDIO_LEVEL)
        self._emit_state("idle")

        if not audio.pcm_bytes:
            return False

        def _run_stt() -> None:
            t0 = time.perf_counter()
            try:
                transcript = self.stt_provider.transcribe(audio, locale=self.locale).strip()
            except Exception as exc:
                self._emit_error(f"No se pudo transcribir el audio: {exc}")
                self._emit_state("idle")
                return
            stt_ms = int((time.perf_counter() - t0) * 1000)
            with self._lock:
                self._last_stt_ms = stt_ms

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
        """Hotkey/button state transitions:
        - speaking -> stop TTS immediately and return to idle (do NOT re-open mic)
        - listening -> send immediately if speech detected (or VAD disabled), else cancel to idle
        - idle -> start listening with adaptive VAD
        """
        if self.is_speaking:
            self.stop_speaking(emit_idle=True)
            return "stopped_speaking"
        if self.is_listening:
            with self._lock:
                if not self._vad_calibrated:
                    self._finalize_calibration_locked()
                has_speech = (not self.vad_config.enabled) or self._vad_speech_detected
            if has_speech:
                self.stop_listening_and_transcribe(reason="manual")
                return "transcribing"
            self.cancel_listening(reason="manual")
            return "cancelled"
        ok = self.start_listening()
        return "listening" if ok else "error"

    def _is_generation_active(self, gen: int) -> bool:
        with self._lock:
            return (
                gen == self._playback_gen
                and self._is_speaking
                and not self._closed
                and not self._is_listening
            )

    def speak(
        self,
        raw_text: str,
        *,
        force: bool = False,
        agent_ms: int | None = None,
    ) -> bool:
        """Sanitize, chunk by sentence, and pipeline TTS playback with strict half-duplex."""
        with self._lock:
            if self._closed:
                return False
            if self._muted and not force:
                return False
            if self._is_listening:
                # Strict half-duplex: never play TTS over an active mic capture
                return False

        clean_text = sanitize_for_speech(raw_text)
        sentences = chunk_sentences(clean_text)
        if not sentences:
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
            captured_stt_ms = self._last_stt_ms
            self._last_stt_ms = None

        self._emit_state("speaking")
        self._emit_playback(SpeechPlaybackEvent(kind="started", text=clean_text))

        supports_gapless = callable(getattr(self.playback_backend, "append_audio", None)) and callable(
            getattr(self.playback_backend, "mark_stream_end", None)
        )

        # Shared queue state for sequential fallback backends (without gapless append_audio)
        seq_lock = threading.Lock()
        seq_queue: deque[tuple[AudioBuffer, str]] = deque()
        seq_state: dict[str, Any] = {
            "playing": False,
            "producer_done": False,
            "last_provider": "",
        }

        def _finish_playback(provider_used: str) -> None:
            with self._lock:
                if my_gen != self._playback_gen:
                    return
                self._is_speaking = False
            self._emit_level(ZERO_AUDIO_LEVEL)
            self._emit_playback(SpeechPlaybackEvent(kind="finished", provider=provider_used))
            self._emit_state("idle")

        def _fail_playback(provider_used: str, err: str) -> None:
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

        def _make_level_cb(provider_used: str) -> Callable[[AudioLevelFrame], None]:
            def _on_play_level(frame: AudioLevelFrame) -> None:
                if not self._is_generation_active(my_gen):
                    return
                self._emit_level(frame)
                self._emit_playback(
                    SpeechPlaybackEvent(kind="level", provider=provider_used, level=frame)
                )

            return _on_play_level

        def _start_next_sequential() -> None:
            with seq_lock:
                if not self._is_generation_active(my_gen):
                    seq_queue.clear()
                    seq_state["playing"] = False
                    return
                if seq_state["playing"]:
                    return
                if not seq_queue:
                    should_finish = bool(seq_state["producer_done"])
                    last_prov = str(seq_state["last_provider"])
                else:
                    next_audio, next_provider = seq_queue.popleft()
                    seq_state["playing"] = True
                    seq_state["last_provider"] = next_provider
                    should_finish = False
                    last_prov = next_provider

            if should_finish:
                _finish_playback(last_prov)
                return

            if not seq_state["playing"]:
                return

            def _on_chunk_done() -> None:
                with seq_lock:
                    seq_state["playing"] = False
                if self._is_generation_active(my_gen):
                    _start_next_sequential()

            try:
                self.playback_backend.start_playback(
                    next_audio,
                    on_level=_make_level_cb(next_provider),
                    on_finished=_on_chunk_done,
                    on_error=lambda err: _fail_playback(next_provider, err),
                )
            except Exception as exc:
                _fail_playback(next_provider, str(exc))

        def _produce_sentences() -> None:
            gapless_started = False
            last_provider = ""
            t_speak_start = time.perf_counter()
            first_chunk_logged = False
            for idx, sentence in enumerate(sentences):
                if not self._is_generation_active(my_gen):
                    return

                t0 = time.perf_counter()
                try:
                    audio = self.tts_provider.synthesize(sentence)
                except Exception as exc:
                    if not self._is_generation_active(my_gen):
                        return
                    if not gapless_started and idx == 0:
                        with self._lock:
                            if my_gen != self._playback_gen:
                                return
                            self._is_speaking = False
                        self._emit_level(ZERO_AUDIO_LEVEL)
                        self._emit_playback(SpeechPlaybackEvent(kind="error", error=str(exc)))
                        self._emit_error(f"No se pudo sintetizar voz: {exc}")
                        self._emit_state("idle")
                    else:
                        if supports_gapless and gapless_started:
                            self.playback_backend.mark_stream_end()  # type: ignore[attr-defined]
                        else:
                            with seq_lock:
                                seq_state["producer_done"] = True
                            _start_next_sequential()
                    return

                chunk_tts_ms = int((time.perf_counter() - t0) * 1000)
                if not self._is_generation_active(my_gen):
                    return
                if not audio.pcm_bytes:
                    continue

                raw_provider = getattr(
                    self.tts_provider,
                    "last_provider_used",
                    getattr(self.tts_provider, "provider_name", "tts"),
                )
                last_provider = str(raw_provider)
                provider_tag = short_provider_tag(last_provider)

                if not first_chunk_logged:
                    first_chunk_logged = True
                    first_chunk_ms = int((time.perf_counter() - t_speak_start) * 1000)
                    with self._lock:
                        self._last_tts_first_chunk_ms = first_chunk_ms
                    stt_part = str(captured_stt_ms) if captured_stt_ms is not None else "-"
                    agent_part = str(agent_ms) if agent_ms is not None else "-"
                    self._log_telemetry(
                        f"[voice] stt_ms={stt_part} agent_ms={agent_part} "
                        f"tts_first_chunk_ms={first_chunk_ms} tts_ms={chunk_tts_ms} "
                        f"provider={provider_tag} rate={audio.sample_rate}"
                    )

                if supports_gapless:
                    if not gapless_started:
                        gapless_started = True
                        try:
                            self.playback_backend.start_playback(  # type: ignore[call-arg]
                                audio,
                                on_level=_make_level_cb(last_provider),
                                on_finished=lambda prov=last_provider: _finish_playback(prov),
                                on_error=lambda err, prov=last_provider: _fail_playback(prov, err),
                                stream_eof=(idx == len(sentences) - 1),
                            )
                        except TypeError:
                            # Defensive fallback if backend signature omits stream_eof
                            self.playback_backend.start_playback(
                                audio,
                                on_level=_make_level_cb(last_provider),
                                on_finished=lambda prov=last_provider: _finish_playback(prov),
                                on_error=lambda err, prov=last_provider: _fail_playback(prov, err),
                            )
                        except Exception as exc:
                            _fail_playback(last_provider, str(exc))
                            return
                    else:
                        try:
                            self.playback_backend.append_audio(audio)  # type: ignore[attr-defined]
                        except Exception as exc:
                            _fail_playback(last_provider, str(exc))
                            return
                else:
                    with seq_lock:
                        seq_queue.append((audio, last_provider))
                        seq_state["last_provider"] = last_provider
                    _start_next_sequential()

            if not self._is_generation_active(my_gen):
                return

            total_tts_ms = int((time.perf_counter() - t_speak_start) * 1000)
            with self._lock:
                self._last_tts_total_ms = total_tts_ms

            if supports_gapless:
                if gapless_started:
                    if len(sentences) > 1:
                        self.playback_backend.mark_stream_end()  # type: ignore[attr-defined]
                else:
                    _finish_playback(last_provider)
            else:
                with seq_lock:
                    seq_state["producer_done"] = True
                _start_next_sequential()

        if self._async_workers:
            threading.Thread(target=_produce_sentences, name="voice-tts-worker", daemon=True).start()
        else:
            _produce_sentences()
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
    from PySide6.QtMultimedia import QAudio, QAudioFormat, QAudioSink, QAudioSource, QMediaDevices

    class _QtAudioCaptureBackend(QObject):
        _request_stop = Signal()

        def __init__(self, qparent: QObject | None = None) -> None:
            super().__init__(qparent)
            self._source: QAudioSource | None = None
            self._io: object | None = None
            self._buf_lock = threading.Lock()
            self._buffer = bytearray()
            self._sample_rate = 16000
            self._on_level: Callable[[AudioLevelFrame], None] | None = None
            self._stopping = False
            self._request_stop.connect(
                self._stop_source_on_qt_thread,
                Qt.ConnectionType.QueuedConnection,
            )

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
            if self._io is None or self._stopping:
                return
            data = bytes(self._io.readAll())  # type: ignore[attr-defined]
            if not data:
                return
            with self._buf_lock:
                self._buffer.extend(data)
            on_level = self._on_level
            if on_level is not None:
                # FFT on the latest 512 bytes for orb bands, but peak RMS across the full
                # chunk so larger WASAPI buffers (e.g. 48 kHz) never hide speech before the tail.
                sample_slice = data[-512:] if len(data) > 512 else data
                frame = analyze_pcm16_frame(sample_slice, sample_rate=self._sample_rate, channels=1)
                if len(data) > 512:
                    chunk_peak = _pcm16_peak_compressed_rms(data)
                    if chunk_peak > frame.rms:
                        frame = AudioLevelFrame(
                            rms=chunk_peak,
                            low=frame.low,
                            mid=frame.mid,
                            high=frame.high,
                        )
                on_level(frame)

        def _stop_source_on_qt_thread(self) -> None:
            if self._stopping:
                return
            self._stopping = True
            try:
                if self._io is not None:
                    try:
                        self._io.readyRead.disconnect(self._on_ready_read)  # type: ignore[attr-defined]
                    except Exception:
                        pass
                    try:
                        tail = bytes(self._io.readAll())  # type: ignore[attr-defined]
                        if tail:
                            with self._buf_lock:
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
            finally:
                self._stopping = False

        def stop(self) -> AudioBuffer:
            if QThread.currentThread() is self.thread():
                self._stop_source_on_qt_thread()
            else:
                self._on_level = None
                self._request_stop.emit()

            with self._buf_lock:
                pcm = bytes(self._buffer)
                self._buffer.clear()
            return AudioBuffer(
                pcm_bytes=pcm,
                sample_rate=self._sample_rate,
                channels=1,
                sample_width=2,
            )

    class _QtAudioPlaybackBackend(QObject):
        """Underrun-free QAudioSink player with ~350 ms buffer, gapless sentence append,
        and decoupled playback-head FFT sampling that never blocks write()."""

        _request_start = Signal(object, object, object, object, bool)
        _request_append = Signal(object)
        _request_eof = Signal()
        _request_stop = Signal()

        def __init__(self, qparent: QObject | None = None) -> None:
            super().__init__(qparent)
            self._sink: QAudioSink | None = None
            self._io: object | None = None
            self._out_pcm = bytearray()
            self._mono_pcm = bytearray()
            self._offset: int = 0
            self._out_rate: int = 24000
            self._out_channels: int = 1
            self._out_is_float: bool = False
            self._out_bytes_per_frame: int = 2
            self._stream_eof: bool = True
            self._drain_deadline: float | None = None
            self._on_level: Callable[[AudioLevelFrame], None] | None = None
            self._on_finished: Callable[[], None] | None = None
            self._on_error: Callable[[str], None] | None = None

            # High-precision timer solely for feeding QAudioSink bytesFree() greedily (no FFT here!)
            self._feed_timer = QTimer(self)
            self._feed_timer.setTimerType(Qt.TimerType.PreciseTimer)
            self._feed_timer.setInterval(15)
            self._feed_timer.timeout.connect(self._feed_sink)

            # Separate lightweight timer sampling a tiny copy at processedUSecs() for the orb
            self._level_timer = QTimer(self)
            self._level_timer.setInterval(33)
            self._level_timer.timeout.connect(self._sample_playback_level)

            self._request_start.connect(
                self._start_on_qt_thread,
                Qt.ConnectionType.QueuedConnection,
            )
            self._request_append.connect(
                self._append_on_qt_thread,
                Qt.ConnectionType.QueuedConnection,
            )
            self._request_eof.connect(
                self._mark_eof_on_qt_thread,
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
            stream_eof: bool = True,
        ) -> None:
            self._request_start.emit(audio, on_level, on_finished, on_error, bool(stream_eof))

        def append_audio(self, audio: AudioBuffer) -> None:
            self._request_append.emit(audio)

        def mark_stream_end(self) -> None:
            self._request_eof.emit()

        def stop(self) -> None:
            if QThread.currentThread() is self.thread():
                self._stop_on_qt_thread()
            else:
                self._request_stop.emit()

        def _negotiate_format(self, device: Any, audio: AudioBuffer) -> tuple[QAudioFormat, bool]:
            """Choose a clean device-supported QAudioFormat without assuming raw rate works."""
            native = QAudioFormat()
            native.setSampleRate(int(audio.sample_rate))
            native.setChannelCount(int(audio.channels))
            native.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if device.isFormatSupported(native):
                return native, False

            pref = device.preferredFormat()
            int16_pref = QAudioFormat(pref)
            int16_pref.setSampleFormat(QAudioFormat.SampleFormat.Int16)
            if device.isFormatSupported(int16_pref):
                return int16_pref, False

            float_pref = QAudioFormat(pref)
            float_pref.setSampleFormat(QAudioFormat.SampleFormat.Float)
            if device.isFormatSupported(float_pref):
                return float_pref, True

            return pref, (pref.sampleFormat() == QAudioFormat.SampleFormat.Float)

        def _prepare_chunk_bytes(self, audio: AudioBuffer) -> tuple[bytes, bytes]:
            """Return (device_output_bytes, mono_pcm16_bytes_at_out_rate) strictly in RAM."""
            mono_adapted = adapt_pcm16_buffer(
                audio,
                target_sample_rate=self._out_rate,
                target_channels=1,
            )
            if self._out_channels == 1:
                out_pcm16 = mono_adapted.pcm_bytes
            else:
                out_pcm16 = adapt_pcm16_buffer(
                    mono_adapted,
                    target_sample_rate=self._out_rate,
                    target_channels=self._out_channels,
                ).pcm_bytes

            out_bytes = _pcm16_to_float32_bytes(out_pcm16) if self._out_is_float else out_pcm16
            return out_bytes, mono_adapted.pcm_bytes

        def _start_on_qt_thread(
            self,
            audio: AudioBuffer,
            on_level: Callable[[AudioLevelFrame], None],
            on_finished: Callable[[], None],
            on_error: Callable[[str], None],
            stream_eof: bool,
        ) -> None:
            self._stop_on_qt_thread()
            if not audio.pcm_bytes and stream_eof:
                on_finished()
                return

            device = QMediaDevices.defaultAudioOutput()
            if device.isNull():
                on_error("No hay dispositivo de salida de audio predeterminado.")
                return

            fmt, use_float = self._negotiate_format(device, audio)
            self._out_rate = int(fmt.sampleRate())
            self._out_channels = int(fmt.channelCount())
            self._out_is_float = use_float
            bytes_per_sample = 4 if use_float else 2
            self._out_bytes_per_frame = max(2, self._out_channels * bytes_per_sample)

            out_bytes, mono_bytes = self._prepare_chunk_bytes(audio)
            self._out_pcm = bytearray(out_bytes)
            self._mono_pcm = bytearray(mono_bytes)
            self._offset = 0
            self._stream_eof = bool(stream_eof)
            self._drain_deadline = None
            self._on_level = on_level
            self._on_finished = on_finished
            self._on_error = on_error

            sink = QAudioSink(device, fmt, self)
            # Generous ~350 ms hardware buffer to eliminate timer jitter underruns
            target_buf = max(16384, int(fmt.bytesForDuration(TARGET_PLAYBACK_BUFFER_MS * 1000)))
            sink.setBufferSize(target_buf)
            sink.stateChanged.connect(self._on_sink_state_changed)

            io_dev = sink.start()
            if io_dev is None:
                sink.deleteLater()
                on_error("No se pudo iniciar la salida de audio.")
                return

            self._sink = sink
            self._io = io_dev

            # Pre-fill the entire ~350 ms buffer immediately before waiting on timer
            self._feed_sink()
            self._feed_timer.start()
            self._level_timer.start()

        def _append_on_qt_thread(self, audio: AudioBuffer) -> None:
            if self._sink is None or not audio.pcm_bytes:
                return
            out_bytes, mono_bytes = self._prepare_chunk_bytes(audio)
            self._out_pcm.extend(out_bytes)
            self._mono_pcm.extend(mono_bytes)
            self._drain_deadline = None
            self._feed_sink()

        def _mark_eof_on_qt_thread(self) -> None:
            self._stream_eof = True
            self._feed_sink()

        def _on_sink_state_changed(self, state: Any) -> None:
            if (
                state == QAudio.State.IdleState
                and self._stream_eof
                and self._offset >= len(self._out_pcm)
            ):
                self._complete_playback()

        def _feed_sink(self) -> None:
            if self._sink is None or self._io is None:
                self._feed_timer.stop()
                return

            # Greedy non-blocking fill: top up bytesFree() completely so buffer never starves
            align = self._out_bytes_per_frame
            for _ in range(8):
                if self._offset >= len(self._out_pcm):
                    break
                free = int(self._sink.bytesFree())
                usable_free = free - (free % align)
                if usable_free < align:
                    break
                remaining = len(self._out_pcm) - self._offset
                take = min(usable_free, remaining)
                take -= take % align
                if take < align:
                    break
                written = int(
                    self._io.write(bytes(self._out_pcm[self._offset : self._offset + take]))  # type: ignore[attr-defined]
                )
                if written <= 0:
                    break
                self._offset += written

            if self._offset < len(self._out_pcm):
                return

            if not self._stream_eof:
                return

            # Wait cleanly for the ~350 ms hardware buffer to finish draining
            total_frames = len(self._out_pcm) // max(1, self._out_bytes_per_frame)
            total_us = int((total_frames * 1_000_000) / max(1, self._out_rate))
            played_us = int(self._sink.processedUSecs())
            if self._sink.state() == QAudio.State.IdleState or played_us >= max(0, total_us - 15_000):
                self._complete_playback()
                return

            if self._drain_deadline is None:
                remaining_s = max(0.05, (total_us - played_us) / 1_000_000.0)
                self._drain_deadline = time.monotonic() + min(1.2, remaining_s + 0.25)
            elif time.monotonic() >= self._drain_deadline:
                self._complete_playback()

        def _sample_playback_level(self) -> None:
            """Non-blocking FFT sample at actual speaker head (processedUSecs), decoupled from write()."""
            if self._sink is None or self._on_level is None or not self._mono_pcm:
                return
            played_us = max(0, int(self._sink.processedUSecs()))
            sample_idx = int((played_us * self._out_rate) / 1_000_000)
            byte_pos = min(len(self._mono_pcm), sample_idx * 2)
            byte_pos -= byte_pos % 2
            window_bytes = 512  # 256 samples -> exact FFT window
            start = max(0, byte_pos - window_bytes)
            end = min(len(self._mono_pcm), start + window_bytes)
            if end - start < 2:
                return
            sample_copy = bytes(self._mono_pcm[start:end])
            frame = analyze_pcm16_frame(sample_copy, sample_rate=self._out_rate, channels=1)
            self._on_level(frame)

        def _complete_playback(self) -> None:
            finished_cb = self._on_finished
            self._stop_on_qt_thread()
            if finished_cb is not None:
                finished_cb()

        def _stop_on_qt_thread(self) -> None:
            self._feed_timer.stop()
            self._level_timer.stop()
            if self._sink is not None:
                try:
                    self._sink.stateChanged.disconnect(self._on_sink_state_changed)
                except Exception:
                    pass
                try:
                    self._sink.stop()
                except Exception:
                    pass
                self._sink.deleteLater()
            self._sink = None
            self._io = None
            self._out_pcm.clear()
            self._mono_pcm.clear()
            self._offset = 0
            self._stream_eof = True
            self._drain_deadline = None
            self._on_level = None
            self._on_finished = None
            self._on_error = None

    qparent = parent if isinstance(parent, QObject) else None
    return _QtAudioCaptureBackend(qparent), _QtAudioPlaybackBackend(qparent)
