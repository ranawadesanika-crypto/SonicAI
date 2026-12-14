import numpy as np
from scipy.signal import periodogram


def generate_insights(audio, sample_rate):
    """
    Generate rule-based audio quality insights.
    Supports mono and multichannel audio.
    """

    audio = np.asarray(audio, dtype=np.float32)

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    # Convert to mono for analysis
    if audio.ndim == 2:
        if audio.shape[0] <= 8:
            mono = np.mean(audio, axis=0)
        else:
            mono = np.mean(audio, axis=1)
    elif audio.ndim == 1:
        mono = audio
    else:
        raise ValueError("Unsupported audio dimensions.")

    if mono.size == 0:
        raise ValueError("Audio contains no samples.")

    # Basic measurements
    rms = float(np.sqrt(np.mean(mono ** 2)))
    peak = float(np.max(np.abs(mono)))
    clipping = float(np.mean(np.abs(mono) >= 0.999) * 100)

    # Spectral centroid
    frequencies, power = periodogram(mono, fs=sample_rate)

    if np.sum(power) > 0:
        centroid = float(
            np.sum(frequencies * power) / np.sum(power)
        )
    else:
        centroid = 0.0

    metrics = {
        "RMS Level": round(rms, 5),
        "Peak Level": round(peak, 5),
        "Clipping": round(clipping, 3),
        "Spectral Centroid (Hz)": round(centroid, 2),
    }

    insights = []

    if clipping > 1:
        insights.append({
            "level": "Warning",
            "message": "Audio clipping detected. Recording level may be too high."
        })

    if rms < 0.01:
        insights.append({
            "level": "Notice",
            "message": "Audio level is very low. Check recording volume."
        })

    if peak > 0.98:
        insights.append({
            "level": "Warning",
            "message": "Peak level is close to the maximum digital limit."
        })

    if rms >= 0.01 and clipping < 1:
        insights.append({
            "level": "Good",
            "message": "No major level or clipping issue detected."
        })

    if centroid > 5000:
        insights.append({
            "level": "Info",
            "message": "Audio has relatively strong high-frequency content."
        })

    if centroid < 500:
        insights.append({
            "level": "Info",
            "message": "Audio has relatively strong low-frequency content."
        })

    if not insights:
        insights.append({
            "level": "Info",
            "message": "Basic audio analysis completed."
        })

    return {
        "metrics": metrics,
        "insights": insights
    }