
import ast
import importlib.util
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

CORE_FILES = [
    "__init__.py",
    "neural_enhancement.py",
    "evaluation.py",
    "instrument_denoising.py",
]

ADDITIONAL_FILES = [
    "audio_analysis.py",
    "source_separation.py",
    "audio_comparison.py",
    "history_manager.py",
    "audio_export.py",
    "preset_manager.py",
    "audio_visualization.py",
    "processing_controller.py",
    "ai_insights.py",
    "sonicai_engine.py",
    "audio_utils.py",
]

DEPENDENCIES = [
    "numpy",
    "pandas",
    "librosa",
    "soundfile",
    "scipy",
    "streamlit",
    "plotly",
    "audio_separator",
]

def check_file(filename, required=True):
    path = BASE_DIR / filename

    if not path.exists():
        status = "MISSING"
        category = "CORE" if required else "OPTIONAL"
        print(f"[{status}] {category}: {filename}")
        return

    try:
        source = path.read_text(encoding="utf-8")
        ast.parse(source, filename=filename)
        print(f"[PASS] FILE: {filename}")
    except SyntaxError as error:
        print(f"[ERROR] SYNTAX: {filename} - Line {error.lineno}")
    except Exception as error:
        print(f"[ERROR] READ: {filename} - {error}")

def check_dependency(name):
    try:
        available = importlib.util.find_spec(name) is not None
        status = "PASS" if available else "NOT INSTALLED"
        print(f"[{status}] PACKAGE: {name}")
    except Exception as error:
        print(f"[CHECK ERROR] PACKAGE: {name} - {error}")

def main():
    print("\nSONICAI MODULE COMPATIBILITY CHECK")
    print("=" * 45)

    print("\nCORE FILES")
    for filename in CORE_FILES:
        check_file(filename, required=True)

    print("\nADDITIONAL MODULES")
    for filename in ADDITIONAL_FILES:
        check_file(filename, required=False)

    print("\nDEPENDENCY CHECK")
    for dependency in DEPENDENCIES:
        check_dependency(dependency)

    print("\n" + "=" * 45)
    print("CHECK COMPLETE")
    print("This checks file presence and Python syntax.")
    print("It does not load models or test audio processing.")

if __name__ == "__main__":
    main()
