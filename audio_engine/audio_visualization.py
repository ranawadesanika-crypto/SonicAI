
import numpy as np
from .audio_utils import to_channels_first, to_mono


def prepare_audio(audio, sample_rate):
    """Convert audio into a clean mono signal."""

    if sample_rate <= 0:
        raise ValueError("Invalid sample rate.")

    audio = to_channels_first(audio)

    if audio.size == 0:
        raise ValueError("Audio is empty.")

    if not np.all(np.isfinite(audio)):
        raise ValueError("Audio contains invalid values.")

    return np.nan_to_num(
        to_mono(audio)
    ).astype(np.float32)


def get_waveform(audio, sample_rate, points=1500):
    """Prepare waveform visualization data."""

    audio = prepare_audio(audio, sample_rate)

    if len(audio) == 0:
        raise ValueError("No audio samples available.")

    points = max(2, min(int(points), len(audio)))

    indices = np.linspace(
        0, len(audio) - 1, points
    ).astype(int)

    times = indices / sample_rate

    return {
        "time": times.tolist(),
        "amplitude": audio[indices].tolist()
    }


def get_frequency_spectrum(audio, sample_rate):
    """Calculate frequency spectrum."""

    audio = prepare_audio(audio, sample_rate)

    window = np.hanning(len(audio))
    spectrum = np.abs(np.fft.rfft(audio * window))

    frequencies = np.fft.rfftfreq(
        len(audio), d=1 / sample_rate
    )

    return {
        "frequency": frequencies.tolist(),
        "magnitude": spectrum.tolist()
    }


def get_spectrogram(
    audio,
    sample_rate,
    frame_size=1024,
    hop_size=512
):
    """Calculate spectrogram data using STFT."""

    if frame_size < 2 or hop_size < 1:
        raise ValueError("Invalid frame or hop size.")

    audio = prepare_audio(audio, sample_rate)

    if len(audio) < frame_size:
        audio = np.pad(
            audio,
            (0, frame_size - len(audio))
        )

    frames = np.lib.stride_tricks.sliding_window_view(
        audio, frame_size
    )[::hop_size]

    window = np.hanning(frame_size)

    spectrum = np.abs(
        np.fft.rfft(frames * window, axis=1)
    )

    frequencies = np.fft.rfftfreq(
        frame_size, d=1 / sample_rate
    )

    times = (
        np.arange(len(frames)) * hop_size
    ) / sample_rate

    return {
        "time": times.tolist(),
        "frequency": frequencies.tolist(),
        "magnitude": spectrum.T.tolist()
    }
