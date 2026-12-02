"""Audio decoding and NumPy features for Whisper Tiny.en."""

from io import BytesIO

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
CHUNK_SAMPLES = 30 * SAMPLE_RATE
N_FFT = 400
HOP_LENGTH = 160
N_MELS = 80


def decode_audio(audio_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode audio to float32 samples and return the original sample rate."""
    return sf.read(BytesIO(audio_bytes), dtype="float32")


def hz_to_mel_slaney(frequency: float | np.ndarray) -> np.ndarray:
    """Convert Hz to Slaney Mel, with a linear scale below 1 kHz."""
    frequency = np.asarray(frequency, dtype=np.float64)
    log_step = np.log(6.4) / 27
    return np.where(
        frequency <= 1_000,
        frequency * 3 / 200,
        15 + np.log(np.maximum(frequency, 1_000) / 1_000) / log_step,
    )


def mel_to_hz_slaney(mel: float | np.ndarray) -> np.ndarray:
    """Invert the Slaney Mel scale."""
    mel = np.asarray(mel, dtype=np.float64)
    log_step = np.log(6.4) / 27
    return np.where(mel <= 15, mel * 200 / 3, 1_000 * np.exp((mel - 15) * log_step))


def slaney_mel_filter_bank() -> np.ndarray:
    """Return Whisper's area-normalized triangular filters, shaped (80, 201)."""
    mel_edges = np.linspace(0, hz_to_mel_slaney(SAMPLE_RATE / 2), N_MELS + 2)
    hz_edges = mel_to_hz_slaney(mel_edges)
    left, center, right = hz_edges[:-2, None], hz_edges[1:-1, None], hz_edges[2:, None]
    frequencies = np.fft.rfftfreq(N_FFT, d=1 / SAMPLE_RATE)
    rising = (frequencies - left) / (center - left)
    falling = (right - frequencies) / (right - center)
    triangles = np.maximum(0, np.minimum(rising, falling))
    return (triangles * (2 / (right - left))).astype(np.float32)


def whisper_log_mel(waveform: np.ndarray, sample_rate: int) -> np.ndarray:
    """Return float32 features (80, 3000) for one mono 16 kHz waveform.

    Right-pad with zeros or truncate to 30 seconds before computing the STFT.
    """
    if sample_rate != SAMPLE_RATE:
        raise ValueError(
            f"Whisper expects {SAMPLE_RATE} Hz audio, got {sample_rate} Hz"
        )
    waveform = np.asarray(waveform, dtype=np.float32)
    if waveform.ndim != 1 or not np.isfinite(waveform).all():
        raise ValueError("Expected a finite mono waveform")

    waveform = waveform[:CHUNK_SAMPLES]
    padded = np.pad(waveform, (0, CHUNK_SAMPLES - waveform.size))
    centered = np.pad(padded, N_FFT // 2, mode="reflect")
    # Centering produces 3001 frames. Whisper discards the last one.
    frames = np.lib.stride_tricks.sliding_window_view(centered, N_FFT)[::HOP_LENGTH][
        :-1
    ]
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(N_FFT) / N_FFT)).astype(
        np.float32
    )
    power = np.abs(np.fft.rfft(frames * window, axis=-1)) ** 2

    mel_power = slaney_mel_filter_bank() @ power.T
    log_mel = np.log10(np.maximum(mel_power, 1e-10))
    return (np.maximum(log_mel, log_mel.max() - 8.0) + 4.0) / 4.0
