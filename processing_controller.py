"""Central processing coordinator for SonicAI audio enhancement modes."""
from __future__ import annotations

import time
import numpy as np
from scipy.signal import butter, sosfiltfilt


def run_processing(audio, sample_rate, mode, **settings):
    """Run one supported processing mode and return audio plus metadata.

    Modes: 'speech', 'instrument', or 'dsp'. Input/output audio uses
    channels-first layout for multichannel arrays, matching SonicAI modules.
    """
    samples = np.asarray(audio, dtype=np.float32)
    if samples.size == 0 or not np.all(np.isfinite(samples)):
        raise ValueError("Audio is empty or contains invalid samples.")
    if not isinstance(sample_rate, (int, np.integer)) or sample_rate <= 0:
        raise ValueError("Sample rate must be a positive integer.")

    started = time.perf_counter()

    if mode == "speech":
        from audio_engine.neural_enhancement import enhance_audio
        output = enhance_audio(samples, int(sample_rate))
        label = "DeepFilterNet speech enhancement"

    elif mode == "instrument":
        from audio_engine.instrument_denoising import reduce_instrument_noise
        output = reduce_instrument_noise(
            samples,
            int(sample_rate),
            noise_seconds=float(settings.get("noise_seconds", 1.0)),
            strength=float(settings.get("strength", 0.35)),
        )
        label = "Instrument environmental-noise reduction"

    elif mode == "dsp":
        operation = str(settings.get("operation", "Normalize amplitude"))
        cutoff = float(settings.get("cutoff", 100))
        level = float(settings.get("strength", 1.0))
        if not 0.1 <= level <= 1.0:
            raise ValueError("Output level must be between 0.1 and 1.0.")

        channels = [samples] if samples.ndim == 1 else [samples[i] for i in range(samples.shape[0])]
        processed = []
        for channel in channels:
            channel = np.asarray(channel, dtype=np.float32)
            if operation == "Normalize amplitude":
                peak = float(np.max(np.abs(channel))) if channel.size else 0.0
                result = channel * (0.95 / peak) if peak > 0 else channel.copy()
            elif operation in ("High-pass filter", "Low-pass filter"):
                nyquist = int(sample_rate) / 2.0
                frequency = min(max(cutoff, 20.0), nyquist * 0.95)
                kind = "highpass" if operation == "High-pass filter" else "lowpass"
                sos = butter(4, frequency, btype=kind, fs=int(sample_rate), output="sos")
                # Very short clips cannot be safely passed through filtfilt.
                padlen = 3 * (2 * len(sos) + 1)
                result = sosfiltfilt(sos, channel, padlen=min(padlen, max(0, len(channel) - 1))) if len(channel) > 2 else channel.copy()
            else:
                raise ValueError(f"Unsupported DSP operation: {operation}")
            processed.append(np.clip(result * level, -1.0, 1.0).astype(np.float32))
        output = processed[0] if len(processed) == 1 else np.vstack(processed)
        label = operation

    else:
        raise ValueError("Unknown processing mode. Choose speech, instrument, or dsp.")

    output = np.asarray(output, dtype=np.float32)
    if output.size == 0 or not np.all(np.isfinite(output)):
        raise RuntimeError("Processing returned empty or invalid audio.")
    elapsed = time.perf_counter() - started
    return {"audio": output, "processing_time": elapsed, "mode": mode, "label": label}
