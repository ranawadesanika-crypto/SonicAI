
import io
import numpy as np
import pandas as pd
import librosa


def analyze_audio_batch(uploaded_files):
    """
    Analyze multiple audio files and return a comparison DataFrame.
    Each uploaded file must provide a name and readable bytes.
    """

    if not uploaded_files:
        raise ValueError("No audio files were provided.")

    results = []

    for uploaded_file in uploaded_files:
        name = getattr(uploaded_file, "name", "audio")

        try:
            raw_bytes = uploaded_file.getvalue()

            if not raw_bytes:
                raise ValueError("File is empty.")

            audio, sample_rate = librosa.load(
                io.BytesIO(raw_bytes),
                sr=None,
                mono=False
            )

            audio = np.asarray(audio, dtype=np.float32)

            if audio.size == 0 or not np.all(np.isfinite(audio)):
                raise ValueError("Audio contains invalid samples.")

            if audio.ndim == 1:
                channels = 1
                mono = audio
            else:
                channels = audio.shape[0]
                mono = np.mean(audio, axis=0)

            rms = float(np.sqrt(np.mean(mono ** 2)))
            peak = float(np.max(np.abs(mono)))
            clipping = float(
                np.mean(np.abs(mono) >= 0.999) * 100
            )

            results.append({
                "File": name,
                "Status": "Success",
                "Duration (s)": round(len(mono) / sample_rate, 2),
                "Sample Rate (Hz)": sample_rate,
                "Channels": channels,
                "RMS": round(rms, 5),
                "Peak": round(peak, 5),
                "Clipping (%)": round(clipping, 3),
                "Error": ""
            })

        except Exception as error:
            results.append({
                "File": name,
                "Status": "Failed",
                "Duration (s)": None,
                "Sample Rate (Hz)": None,
                "Channels": None,
                "RMS": None,
                "Peak": None,
                "Clipping (%)": None,
                "Error": str(error)
            })

    return pd.DataFrame(results)
