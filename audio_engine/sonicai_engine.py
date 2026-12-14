
from .processing_controller import process_result
from .ai_insights import generate_insights


def run_sonicai(
    original_audio,
    enhanced_audio,
    sample_rate,
    filename,
    preset_name="Balanced Enhancement"
):
    """
    Central SonicAI result-processing interface.
    """

    # Process and organize audio results
    result = process_result(
        original_audio=original_audio,
        enhanced_audio=enhanced_audio,
        sample_rate=sample_rate,
        filename=filename,
        preset_name=preset_name
    )

    # Generate measurement-based AI insights
    insights = generate_insights(
        original_analysis=result["original_analysis"],
        enhanced_analysis=result["enhanced_analysis"],
        comparison=result["comparison"]
    )

    result["ai_insights"] = insights

    result["platform"] = {
        "name": "SonicAI",
        "version": "1.0",
        "processing_status": "Completed"
    }

    return result
