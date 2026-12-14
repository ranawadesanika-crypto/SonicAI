
import wave
from pathlib import Path
import numpy as np

from .audio_utils import to_channels_first


def export_audio(
    audio,
    sample_rate,
    output_path,
    audio_format="wav"
):
    """Export processed audio as a WAV file."""

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    audio = to_channels_first(audio)

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    audio = np.clip(audio, -1.0, 1.0)

    output_path = Path(output_path)
    audio_format = audio_format.lower().replace(".", "")

    if audio_format != "wav":
        raise ValueError("WAV export only is supported.")

    if output_path.suffix.lower() != ".wav":
        output_path = output_path.with_suffix(".wav")

    output_path.parent.mkdir(
        parents=True, exist_ok=True
    )

    # Convert (channels, samples) to (samples, channels)
    pcm_audio = (
        audio.T * 32767
    ).astype("<i2")

    channels = int(audio.shape[0])

    with wave.open(str(output_path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(int(sample_rate))
        wav_file.writeframes(pcm_audio.tobytes())

    return {
        "success": True,
        "file_path": str(output_path),
        "format": "WAV",
        "sample_rate": int(sample_rate),
        "channels": channels,
        "size_bytes": output_path.stat().st_size
    }
