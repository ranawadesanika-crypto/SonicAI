
import numpy as np


def to_channels_first(audio):
    """Standardize audio into (channels, samples) format."""

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim == 1:
        return audio.reshape(1, -1)

    if audio.ndim != 2:
        raise ValueError("Audio must be mono or stereo.")

    # Detect sample-first layout
    if audio.shape[0] > 8 and audio.shape[1] <= 8:
        audio = audio.T

    return audio


def to_mono(audio):
    """Convert audio to mono without changing its duration."""

    audio = to_channels_first(audio)

    if audio.shape[0] == 1:
        return audio[0]

    return np.mean(audio, axis=0)


def validate_audio(audio, sample_rate):
    """Validate audio before processing."""

    audio = to_channels_first(audio)

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    return audio


def get_audio_information(audio, sample_rate):
    """Return basic audio properties."""

    audio = validate_audio(audio, sample_rate)

    return {
        "channels": int(audio.shape[0]),
        "samples": int(audio.shape[1]),
        "sample_rate": int(sample_rate),
        "duration": round(
            audio.shape[1] / sample_rate, 3
        ),
        "is_stereo": audio.shape[0] == 2
    }
