
PRESETS = {
    "Speech Cleanup": {
        "description": "Reduce background noise while retaining speech clarity.",
        "mode": "speech",
        "noise_reduction": 0.75,
        "voice_preservation": 0.95,
        "instrument_preservation": 0.0,
        "strength": "medium"
    },

    "Guitar Preservation": {
        "description": "Prioritize guitar tone and natural instrument sound.",
        "mode": "instrument",
        "noise_reduction": 0.45,
        "voice_preservation": 0.0,
        "instrument_preservation": 0.95,
        "strength": "gentle"
    },

    "Instrument Clarity": {
        "description": "Improve instrument definition while preserving timbre.",
        "mode": "instrument",
        "noise_reduction": 0.55,
        "voice_preservation": 0.0,
        "instrument_preservation": 0.90,
        "strength": "medium"
    },

    "Environmental Noise Reduction": {
        "description": "Target environmental background noise.",
        "mode": "environmental",
        "noise_reduction": 0.70,
        "voice_preservation": 0.50,
        "instrument_preservation": 0.85,
        "strength": "medium"
    },

    "Balanced Enhancement": {
        "description": "Balanced processing for general recordings.",
        "mode": "balanced",
        "noise_reduction": 0.50,
        "voice_preservation": 0.75,
        "instrument_preservation": 0.75,
        "strength": "gentle"
    }
}


def get_all_presets():
    """Return all available presets."""
    return PRESETS


def get_preset(preset_name):
    """Return settings for a selected preset."""

    if preset_name not in PRESETS:
        raise ValueError(
            f"Unknown preset: {preset_name}"
        )

    return PRESETS[preset_name].copy()


def get_preset_names():
    """Return available preset names."""
    return list(PRESETS.keys())


def get_preset_description(preset_name):
    """Return preset description."""

    preset = get_preset(preset_name)
    return preset["description"]
