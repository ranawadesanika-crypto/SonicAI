
from pathlib import Path

from .audio_analysis import analyze_audio
from .audio_comparison import compare_audio
from .audio_export import export_audio
from .history_manager import add_history
from .preset_manager import get_preset
from .audio_visualization import (
    get_waveform,
    get_frequency_spectrum,
    get_spectrogram
)


def process_result(
    original_audio,
    enhanced_audio,
    sample_rate,
    filename,
    preset_name="Balanced Enhancement",
    output_dir="outputs/enhanced"
):
    """
    Organize the results of an already completed
    audio enhancement operation.
    """

    preset = get_preset(preset_name)

    output_path = Path(output_dir) / (
        Path(filename).stem + "_enhanced.wav"
    )

    # Analyze original and enhanced recordings
    original_analysis = analyze_audio(
        original_audio, sample_rate
    )

    enhanced_analysis = analyze_audio(
        enhanced_audio, sample_rate
    )

    # Compare quality metrics
    comparison = compare_audio(
        original_audio,
        enhanced_audio,
        sample_rate
    )

    # Export enhanced audio
    export_result = export_audio(
        enhanced_audio,
        sample_rate,
        output_path,
        audio_format="wav"
    )

    # Prepare visualization data
    visualization = {
        "waveform": get_waveform(
            enhanced_audio, sample_rate
        ),
        "frequency": get_frequency_spectrum(
            enhanced_audio, sample_rate
        ),
        "spectrogram": get_spectrogram(
            enhanced_audio, sample_rate
        )
    }

    # Save processing history
    history_record = add_history(
        filename=filename,
        processing_mode=preset["mode"],
        output_path=export_result["file_path"],
        status="Completed",
        details={
            "preset": preset_name,
            "sample_rate": int(sample_rate),
            "comparison": comparison
        }
    )

    return {
        "success": True,
        "preset": preset,
        "original_analysis": original_analysis,
        "enhanced_analysis": enhanced_analysis,
        "comparison": comparison,
        "export": export_result,
        "visualization": visualization,
        "history": history_record
    }
