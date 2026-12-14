
from pathlib import Path


def separate_audio(
    input_path,
    output_dir="outputs/separated",
    model_filename="UVR-MDX-NET-Inst_HQ_3.onnx"
):
    """
    Separate an audio recording into vocal and instrumental stems.
    """

    try:
        from audio_separator.separator import Separator
    except ImportError:
        raise RuntimeError(
            "audio-separator is not installed."
        )

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Audio file not found: {input_path}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    separator = Separator(
        output_dir=str(output_dir),
        output_format="WAV"
    )

    separator.load_model(model_filename=model_filename)

    output_files = separator.separate(str(input_path))

    results = []

    for filename in output_files:
        path = Path(filename)

        if not path.is_absolute():
            path = output_dir / path

        results.append(str(path))

    if not results:
        raise RuntimeError(
            "Source separation produced no output files."
        )

    return {
        "input": str(input_path),
        "model": model_filename,
        "output_files": results,
        "output_directory": str(output_dir)
    }
