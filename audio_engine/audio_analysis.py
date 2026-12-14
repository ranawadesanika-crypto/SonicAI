
import numpy as np
from .audio_utils import to_channels_first, to_mono


def analyze_audio(audio, sample_rate):
    """Extract technical features from audio."""

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    audio = to_channels_first(audio)

    if audio.size == 0:
        raise ValueError("Audio file is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    mono = to_mono(audio)
    mono = np.nan_to_num(mono).astype(np.float32)

    duration = len(mono) / sample_rate
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(mono ** 2)))

    zero_crossings = np.mean(
        np.abs(np.diff(np.signbit(mono)))
    )

    spectrum = np.abs(np.fft.rfft(mono))
    frequencies = np.fft.rfftfreq(
        len(mono), d=1 / sample_rate
    )

    total_spectrum = np.sum(spectrum)

    spectral_centroid = (
        float(np.sum(frequencies * spectrum) / total_spectrum)
        if total_spectrum > 0 else 0.0
    )

    return {
        "duration_seconds": round(duration, 2),
        "sample_rate": int(sample_rate),
        "channels": int(audio.shape[0]),
        "peak_amplitude": round(peak, 5),
        "rms_level": round(rms, 5),
        "zero_crossing_rate": round(float(zero_crossings), 5),
        "spectral_centroid_hz": round(spectral_centroid, 2),
        "clipping_detected": bool(peak >= 0.999),
        "audio_samples": int(len(mono))
    }
