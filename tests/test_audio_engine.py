
import numpy as np

from audio_engine.audio_utils import validate_audio
from audio_engine.audio_analysis import analyze_audio
from audio_engine.instrument_denoising import reduce_instrument_noise


def test_audio_validation():
    audio = np.zeros((1, 48000), dtype=np.float32)
    result = validate_audio(audio, 48000)
    assert result.size > 0
    assert np.all(np.isfinite(result))


def test_audio_analysis():
    sr = 48000
    t = np.arange(sr, dtype=np.float32) / sr
    audio = (0.2 * np.sin(2 * np.pi * 440 * t)).reshape(1, -1)

    result = analyze_audio(audio, sr)

    assert result is not None


def test_instrument_noise_reduction():
    sr = 48000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    audio = (0.2 * np.sin(2 * np.pi * 220 * t)).reshape(1, -1)

    result = reduce_instrument_noise(
        audio, sr, noise_seconds=0.5, strength=0.5
    )

    assert np.asarray(result).shape == audio.shape
    assert np.all(np.isfinite(result))
