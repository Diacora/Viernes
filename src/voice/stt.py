from __future__ import annotations

import base64
import os
from typing import Any

from src.brain.gemini_agent import DEFAULT_GEMINI_MODEL
from src.voice.interfaces import AudioBuffer, analyze_pcm16_frame

MIN_AUDIO_DURATION_SECONDS = 0.12


def _create_genai_client() -> Any:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "tu_api_key_aqui":
        raise RuntimeError(
            "GEMINI_API_KEY no está configurada para transcripción de voz."
        )
    from google import genai

    return genai.Client(api_key=api_key)


class GeminiAudioSTTProvider:
    """In-memory speech-to-text provider using the official google-genai Interactions API.

    Privacy invariant: audio stays strictly in RAM (never writes .wav files to disk).
    """

    provider_name = "gemini-audio"

    def __init__(
        self,
        *,
        client: Any | None = None,
        model: str | None = None,
    ) -> None:
        self._client = client
        self.model = (
            model
            or os.getenv("VOICE_STT_MODEL")
            or os.getenv("GEMINI_MODEL")
            or DEFAULT_GEMINI_MODEL
        ).strip()

    def _get_client(self) -> Any:
        if self._client is None:
            self._client = _create_genai_client()
        return self._client

    def transcribe(self, audio: AudioBuffer, *, locale: str = "es") -> str:
        """Transcribe an in-memory PCM AudioBuffer via Gemini multimodal Interactions API."""
        if not audio.pcm_bytes or audio.duration_seconds < MIN_AUDIO_DURATION_SECONDS:
            return ""

        # Skip pure digital silence without wasting an API call
        probe = analyze_pcm16_frame(
            audio.pcm_bytes,
            sample_rate=audio.sample_rate,
            channels=audio.channels,
        )
        if probe.rms <= 0.0 and len(audio.pcm_bytes) <= audio.sample_rate * 2:
            # Scan across whole buffer in case energy is later in the clip
            chunk_size = max(640, (audio.sample_rate * audio.sample_width * audio.channels) // 20)
            has_energy = any(
                analyze_pcm16_frame(
                    audio.pcm_bytes[idx : idx + chunk_size],
                    sample_rate=audio.sample_rate,
                    channels=audio.channels,
                ).rms
                > 0.0
                for idx in range(0, len(audio.pcm_bytes), chunk_size)
            )
            if not has_energy:
                return ""

        wav_bytes = audio.to_wav_bytes()
        encoded = base64.b64encode(wav_bytes).decode("ascii")

        instruction = (
            f"Transcribe literalmente el siguiente audio hablado en idioma/región {locale}. "
            "Devuelve únicamente el texto transcrito, sin comillas, sin prefijos, sin Markdown "
            "y cadena vacía si el audio solo contiene silencio o ruido."
        )
        payload_input: list[dict[str, Any]] = [
            {"type": "text", "text": instruction},
            {
                "type": "audio",
                "data": encoded,
                "mime_type": "audio/wav",
            },
        ]

        client = self._get_client()
        interaction = client.interactions.create(
            model=self.model,
            input=payload_input,
        )
        raw_text = (getattr(interaction, "output_text", None) or "").strip()
        if len(raw_text) >= 2 and raw_text[0] == raw_text[-1] and raw_text[0] in {'"', "'"}:
            raw_text = raw_text[1:-1].strip()
        return raw_text
