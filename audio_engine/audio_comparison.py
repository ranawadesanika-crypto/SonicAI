
import numpy as np
from .audio_utils import to_channels_first, to_mono


def compare_audio(original_audio, enhanced_audio, sample_rate):
    """Compare original and enhanced audio recordings."""

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    original_channels = to_channels_first(original_audio)
    enhanced_channels = to_channels_first(enhanced_audio)

    if original_channels.size == 0 or enhanced_channels.size == 0:
        raise ValueError("Audio data cannot be empty.")

    if not np.all(np.isfinite(original_channels)):
        raise ValueError("Original audio contains invalid values.")

    if not np.all(np.isfinite(enhanced_channels)):
        raise ValueError("Enhanced audio contains invalid values.")

    original = to_mono(original_channels).astype(np.float64)
    enhanced = to_mono(enhanced_channels).astype(np.float64)

    original_duration = original.shape[0] / sample_rate
    enhanced_duration = enhanced.shape[0] / sample_rate

    common_length = min(len(original), len(enhanced))

    if common_length == 0:
        raise ValueError("No common audio samples to compare.")

    original = original[:common_length]
    enhanced = enhanced[:common_length]

    original_rms = float(np.sqrt(np.mean(original ** 2)))
    enhanced_rms = float(np.sqrt(np.mean(enhanced ** 2)))

    original_peak = float(np.max(np.abs(original)))
    enhanced_peak = float(np.max(np.abs(enhanced)))

    if original_rms > 0 and enhanced_rms > 0:
        rms_change_db = 20 * np.log10(
            enhanced_rms / original_rms
        )
    else:
        rms_change_db = 0.0

    correlation = 0.0

    if np.std(original) > 0 and np.std(enhanced) > 0:
        correlation = float(
            np.corrcoef(original, enhanced)[0, 1]
        )

    if not np.isfinite(correlation):
        correlation = 0.0

    return {
        "original_rms": round(original_rms, 5),
        "enhanced_rms": round(enhanced_rms, 5),
        "original_peak": round(original_peak, 5),
        "enhanced_peak": round(enhanced_peak, 5),
        "rms_change_db": round(float(rms_change_db), 2),
        "correlation": round(correlation, 4),
        "original_duration": round(original_duration, 2),
        "enhanced_duration": round(enhanced_duration, 2),
        "clipping_detected": bool(enhanced_peak >= 0.999),
        "compared_samples": int(common_length)
    }
