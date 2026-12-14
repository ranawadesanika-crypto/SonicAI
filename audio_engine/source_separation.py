
from pathlib import Path


def separate_audio(
    input_path,
    output_dir="outputs/separated",
    model_filename="UVR-MDX-NET-Inst_HQ_3.onnx"
):
    """
    Separate an audio recording into instrumental and vocal files.
    """

    input_path = Path(input_path)

    if not input_path.is_file():
        raise FileNotFoundError(f"Audio file not found: {input_path}")

    try:
        from audio_separator.separator import Separator
    except ImportError as error:
        raise ImportError(
            "audio-separator is not installed. Install it using "
            "'python -m pip install audio-separator'."
        ) from error

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    separator = Separator(
        output_dir=str(output_path),
        output_format="WAV",
        model_file_dir="models"
    )

    separator.load_model(model_filename=model_filename)

    output_files = separator.separate(str(input_path))

    if not output_files:
        raise RuntimeError("The separation model did not generate output files.")

    results = {}

    for filename in output_files:
        generated_file = Path(filename)

        if not generated_file.is_absolute():
            generated_file = output_path / generated_file

        if generated_file.is_file():
            name = generated_file.stem.lower()

            if "vocal" in name:
                results["vocals"] = str(generated_file)
            elif "instrument" in name:
                results["instrumental"] = str(generated_file)
            else:
                results[generated_file.stem] = str(generated_file)

    if not results:
        raise RuntimeError("No valid separated audio files were found.")

    return results
