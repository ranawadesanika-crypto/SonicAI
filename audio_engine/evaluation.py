
"""
SonicAI - Reference-Free Audio Evaluation
Evaluates signal characteristics without requiring clean reference audio.
"""

import numpy as np


def _prepare_audio(audio):
    audio = np.asarray(audio, dtype=np.float64)

    if audio.ndim not in (1, 2):
        raise ValueError("Audio must be mono or channels-first multi-channel.")

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.isfinite(audio).all():
        raise ValueError("Audio contains invalid values.")

    return audio


def _calculate_metrics(audio, sample_rate):
    channels = audio[np.newaxis, :] if audio.ndim == 1 else audio
    flat = audio.reshape(-1)

    rms = float(np.sqrt(np.mean(flat ** 2)))
    peak = float(np.max(np.abs(flat)))

    clipping_percentage = float(
        np.mean(np.abs(flat) >= 0.999) * 100
    )

    centroids = []

    for channel in channels:
        spectrum = np.abs(np.fft.rfft(channel))
        frequencies = np.fft.rfftfreq(
            len(channel), d=1.0 / sample_rate
        )

        total_energy = np.sum(spectrum)

        centroid = (
            np.sum(frequencies * spectrum) / total_energy
            if total_energy > 0 else 0.0
        )

        centroids.append(float(centroid))

    return {
        "RMS Level": rms,
        "Peak Level": peak,
        "Clipping (%)": clipping_percentage,
        "Spectral Centroid (Hz)": float(np.mean(centroids)),
    }


def evaluate_audio(original, enhanced, sample_rate, processing_time=None):
    """Compare signal measurements before and after enhancement."""

    if sample_rate <= 0:
        raise ValueError("Sample rate must be positive.")

    if processing_time is not None:
        if not np.isfinite(processing_time) or processing_time < 0:
            raise ValueError("Processing time must be a valid non-negative number.")

    original = _prepare_audio(original)
    enhanced = _prepare_audio(enhanced)

    if original.shape != enhanced.shape:
        raise ValueError(
            "Original and enhanced audio must have matching shapes. "
            "Check their channel counts and sample lengths."
        )

    original_metrics = _calculate_metrics(original, sample_rate)
    enhanced_metrics = _calculate_metrics(enhanced, sample_rate)

    comparison = {}

    for metric in original_metrics:
        before = original_metrics[metric]
        after = enhanced_metrics[metric]

        comparison[metric] = {
            "Original": before,
            "Enhanced": after,
            "Change": after - before,
        }

    result = {
        "Original": original_metrics,
        "Enhanced": enhanced_metrics,
        "Comparison": comparison,
    }

    if processing_time is not None:
        result["Processing Time (seconds)"] = float(processing_time)

    return result
