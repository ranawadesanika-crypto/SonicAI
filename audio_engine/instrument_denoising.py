
"""Conservative, instrument-preserving environmental noise reduction.

Uses a noise-only lead-in to estimate steady background noise.
This is classical spectral attenuation, not a trained neural model.
"""

import numpy as np
import librosa
from scipy.ndimage import uniform_filter1d


def _clean_channel(channel, sample_rate, noise_samples, strength):
    channel = np.asarray(channel, dtype=np.float32)

    n_fft = 2048 if len(channel) >= 4096 else 1024
    hop = n_fft // 4

    stft = librosa.stft(
        channel,
        n_fft=n_fft,
        hop_length=hop,
        window="hann"
    )

    magnitude = np.abs(stft)
    phase = np.exp(1j * np.angle(stft))

    noise_stft = librosa.stft(
        channel[:noise_samples],
        n_fft=n_fft,
        hop_length=hop,
        window="hann"
    )

    noise_profile = np.median(
        np.abs(noise_stft), axis=1, keepdims=True
    )

    estimated_noise = noise_profile * (1.25 + 0.9 * strength)

    mask = 1.0 - (
        strength * estimated_noise / (magnitude + 1e-8)
    )

    mask = np.clip(mask, 0.16, 1.0)
    mask = uniform_filter1d(
        mask, size=3, axis=1, mode="nearest"
    )

    cleaned = librosa.istft(
        stft * mask * phase,
        hop_length=hop,
        window="hann",
        length=len(channel)
    )

    return np.asarray(cleaned, dtype=np.float32)


def reduce_instrument_noise(
    audio,
    sample_rate,
    noise_seconds=1.0,
    strength=0.35
):
    """Reduce steady environmental noise.

    Input:
        Mono: (samples,)
        Multi-channel: (channels, samples)

    Output:
        Same layout and sample count.
    """

    source = np.asarray(audio, dtype=np.float32)

    if sample_rate <= 0:
        raise ValueError("Sample rate must be greater than zero.")

    if source.ndim not in (1, 2) or source.size == 0:
        raise ValueError("Audio must be a non-empty mono or multi-channel signal.")

    if not np.isfinite(source).all():
        raise ValueError("Audio contains invalid numeric values.")

    if not np.isfinite(noise_seconds) or noise_seconds < 0.1:
        raise ValueError("Noise duration must be at least 0.1 seconds.")

    if not np.isfinite(strength) or not 0.1 <= strength <= 0.8:
        raise ValueError("Strength must be between 0.1 and 0.8.")

    sample_count = int(noise_seconds * sample_rate)

    if sample_count >= source.shape[-1]:
        raise ValueError(
            "The noise-only lead-in must be shorter than the recording."
        )

    if source.ndim == 1:
        return _clean_channel(
            source, sample_rate, sample_count, strength
        )

    return np.vstack([
        _clean_channel(
            channel, sample_rate, sample_count, strength
        )
        for channel in source
    ])
