"""Pretrained Whisper Tiny.en transcription through Transformers."""

import numpy as np
import torch
from transformers import (
    WhisperFeatureExtractor,
    WhisperForConditionalGeneration,
    WhisperTokenizer,
)

from speech_selection.audio import CHUNK_SAMPLES, SAMPLE_RATE

MODEL_ID = "openai/whisper-tiny.en"


class WhisperASR:
    """A loaded model, tokenizer, and feature extractor for short English recordings."""

    def __init__(
        self,
        model: WhisperForConditionalGeneration,
        tokenizer: WhisperTokenizer,
        feature_extractor: WhisperFeatureExtractor,
    ) -> None:
        self.model: WhisperForConditionalGeneration = model.eval()
        self.tokenizer: WhisperTokenizer = tokenizer
        self.feature_extractor: WhisperFeatureExtractor = feature_extractor

    @classmethod
    def from_pretrained(
        cls,
        *,
        device: str | torch.device = "cpu",
        local_files_only: bool = False,
    ) -> "WhisperASR":
        """Load the checkpoint and its associated preprocessing and tokenizer assets."""
        model: WhisperForConditionalGeneration = (
            WhisperForConditionalGeneration.from_pretrained(
                MODEL_ID, local_files_only=local_files_only
            ).to(device)
        )
        tokenizer: WhisperTokenizer = WhisperTokenizer.from_pretrained(
            MODEL_ID, local_files_only=local_files_only
        )
        feature_extractor: WhisperFeatureExtractor = (
            WhisperFeatureExtractor.from_pretrained(
                MODEL_ID, local_files_only=local_files_only
            )
        )
        return cls(model, tokenizer, feature_extractor)

    def transcribe(
        self,
        waveform: np.ndarray,
        sample_rate: int,
        *,
        num_beams: int = 5,
        max_new_tokens: int = 200,
    ) -> str:
        """Transcribe one mono 16 kHz waveform of at most 30 seconds."""
        if num_beams < 1:
            raise ValueError("num_beams must be at least 1")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be at least 1")
        if sample_rate != SAMPLE_RATE:
            raise ValueError(
                f"Whisper expects {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
            )
        waveform = np.asarray(waveform, dtype=np.float32)
        if waveform.ndim != 1 or not 0 < waveform.size <= CHUNK_SAMPLES:
            raise ValueError("Expected nonempty mono audio of at most 30 seconds")
        if not np.isfinite(waveform).all():
            raise ValueError("Waveform samples must be finite")

        with torch.inference_mode():
            features: torch.Tensor = self.feature_extractor(
                waveform,
                sampling_rate=sample_rate,
                return_tensors="pt",
                padding="max_length",
                do_normalize=False,
            ).input_features
            features = features.to(device=self.model.device, dtype=self.model.dtype)
            ids = self.model.generate(
                input_features=features,
                num_beams=num_beams,
                do_sample=False,
                return_timestamps=False,
                max_new_tokens=max_new_tokens,
            )
        return self.tokenizer.decode(ids[0].tolist(), skip_special_tokens=True)
