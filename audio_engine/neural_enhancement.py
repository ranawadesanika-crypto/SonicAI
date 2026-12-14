"""
SonicAI neural speech enhancement using the bundled DeepFilterNet runtime.

Input audio follows librosa's layout:
- mono: (samples,)
- multi-channel: (channels, samples)

The output preserves the original sample rate, channel count, and sample count.
"""

from math import gcd

import numpy as np
from scipy.signal import resample_poly


MODEL_SAMPLE_RATE = 48000


def _resample_audio(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    """Resample one channel with polyphase filtering."""
    if source_rate == target_rate:
        return np.asarray(audio, dtype=np.float32)

    divisor = gcd(int(source_rate), int(target_rate))
    up = target_rate // divisor
    down = source_rate // divisor

    converted = resample_poly(audio, up, down)
    return np.asarray(converted, dtype=np.float32)


def _match_length(audio: np.ndarray, expected_length: int) -> np.ndarray:
    """Trim or zero-pad to keep the original clip duration stable."""
    audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    if len(audio) > expected_length:
        return audio[:expected_length]

    if len(audio) < expected_length:
        return np.pad(audio, (0, expected_length - len(audio)))

    return audio


def _enhance_one_channel(channel: np.ndarray) -> np.ndarray:
    """Run one mono channel through a fresh DeepFilterNet processor."""
    # Import lazily so the rest of SonicAI can open even if the optional
    # enhancement package is unavailable in another environment.
    from deepfilternet_rs import DeepFilterNetRealtime

    processor = DeepFilterNetRealtime(
        model_path=None,
        log_level="warn",
        compensate_delay=True,
        post_filter_beta=0.0,
    )

    try:
        signal = np.ascontiguousarray(channel, dtype=np.float32)
        main_output = processor.process_chunk(signal)
        final_output = processor.finalize()

        pieces = [
            np.asarray(main_output, dtype=np.float32).reshape(-1)
        ]

        if final_output is not None:
            tail = np.asarray(final_output, dtype=np.float32).reshape(-1)
            if tail.size:
                pieces.append(tail)

        enhanced = np.concatenate(pieces) if pieces else np.zeros(0, dtype=np.float32)
        return _match_length(enhanced, len(signal))

    except Exception:
        try:
            processor.close()
        except Exception:
            pass
        raise


def enhance_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """
    Enhance speech audio and return it at the original sample rate.

    DeepFilterNet operates at 48 kHz. Multi-channel inputs are processed
    channel-by-channel to avoid collapsing stereo recordings to mono.
    """
    if sample_rate <= 0:
        raise ValueError("The audio sample rate must be greater than zero.")

    source = np.asarray(audio, dtype=np.float32)

    if source.ndim not in (1, 2):
        raise ValueError("Audio must be mono or have shape (channels, samples).")

    if source.size == 0:
        raise ValueError("The uploaded audio is empty.")

    if not np.isfinite(source).all():
        raise ValueError("The uploaded audio contains invalid numeric values.")

    mono_input = source.ndim == 1
    channels = [source] if mono_input else [source[index] for index in range(source.shape[0])]

    enhanced_channels = []

    for channel in channels:
        original_length = len(channel)
        at_model_rate = _resample_audio(
            channel,
            int(sample_rate),
            MODEL_SAMPLE_RATE
        )

        enhanced_48k = _enhance_one_channel(at_model_rate)

        back_at_source_rate = _resample_audio(
            enhanced_48k,
            MODEL_SAMPLE_RATE,
            int(sample_rate)
        )

        enhanced_channels.append(
            _match_length(back_at_source_rate, original_length)
        )

    if mono_input:
        result = enhanced_channels[0]
    else:
        result = np.vstack(enhanced_channels)

    return np.clip(result, -1.0, 1.0).astype(np.float32, copy=False)
