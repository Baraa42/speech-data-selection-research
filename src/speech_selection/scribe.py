"""ElevenLabs Scribe v3 adapter for the external ASR benchmark."""

from __future__ import annotations

import os
from io import BytesIO
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike

from speech_selection.audio import SAMPLE_RATE

if TYPE_CHECKING:
    from elevenlabs.client import ElevenLabs
    from elevenlabs.types import SpeechToTextChunkResponseModel


class ScribeError(RuntimeError):
    """The Scribe request failed or returned no usable transcript."""


class ScribeASR:
    """Transcribe with an injected ElevenLabs client."""

    def __init__(self, client: ElevenLabs) -> None:
        self._client = client

    @classmethod
    def from_env(cls) -> ScribeASR:
        """Load the optional SDK and authenticate using ELEVENLABS_API_KEY."""
        api_key = os.environ.get("ELEVENLABS_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Set ELEVENLABS_API_KEY to initialize Scribe")
        try:
            from elevenlabs.client import ElevenLabs
        except ModuleNotFoundError as error:
            if error.name != "elevenlabs":
                raise
            raise RuntimeError(
                "Install the Scribe extra with uv sync --extra scribe"
            ) from None
        return cls(ElevenLabs(api_key=api_key))

    def transcribe(self, waveform: ArrayLike, sample_rate: int) -> str:
        """Encode a mono waveform as 16-bit FLAC and return its transcription."""
        if sample_rate != SAMPLE_RATE:
            raise ValueError(f"Scribe benchmark expects {SAMPLE_RATE} Hz audio")
        samples = np.asarray(waveform, dtype=np.float64)
        if samples.ndim != 1 or samples.size == 0 or not np.isfinite(samples).all():
            raise ValueError("Expected a nonempty, finite mono waveform")
        if samples.min() < -1 or samples.max() > 32767 / 32768:
            raise ValueError(
                "Waveform amplitudes must fit normalized PCM_16 without clipping"
            )
        with BytesIO() as audio:
            sf.write(audio, samples, sample_rate, format="FLAC", subtype="PCM_16")
            audio.seek(0)
            return self._convert(audio).text

    def transcribe_bytes(self, audio_bytes: bytes) -> SpeechToTextChunkResponseModel:
        """Send encoded mono 16 kHz audio as-is and keep the SDK's word metadata."""
        with BytesIO(audio_bytes) as audio:
            try:
                info = sf.info(audio)
            except sf.LibsndfileError:
                raise ValueError("Expected readable encoded audio bytes") from None
            if info.channels != 1 or info.samplerate != SAMPLE_RATE or info.frames <= 0:
                raise ValueError(f"Expected nonempty mono audio at {SAMPLE_RATE} Hz")
            audio.seek(0)
            return self._convert(audio)

    def _convert(self, audio: BytesIO) -> SpeechToTextChunkResponseModel:
        try:
            result = self._client.speech_to_text.convert(
                file=audio,
                model_id="scribe_v3",
                language_code="eng",
                tag_audio_events=False,
                diarize=False,
            )
        except Exception:  # noqa: BLE001 - Injected clients can raise different request errors.
            # SDK error details may include request or response data.
            raise ScribeError(
                "ElevenLabs Scribe transcription request failed"
            ) from None
        text = getattr(result, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise ScribeError("ElevenLabs Scribe returned an empty transcription")
        return result
