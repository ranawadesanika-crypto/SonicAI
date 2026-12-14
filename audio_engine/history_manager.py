
import json
from pathlib import Path
from datetime import datetime


HISTORY_FILE = Path("outputs/history.json")


def load_history():
    """Load previously saved processing records."""

    if not HISTORY_FILE.exists():
        return []

    try:
        with open(HISTORY_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        return data if isinstance(data, list) else []

    except (json.JSONDecodeError, OSError):
        return []


def save_history(history):
    """Save processing records safely."""

    HISTORY_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    temp_file = HISTORY_FILE.with_suffix(".tmp")

    with open(temp_file, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=4, ensure_ascii=False)

    temp_file.replace(HISTORY_FILE)


def add_history(
    filename,
    processing_mode,
    output_path,
    status="Completed",
    details=None
):
    """Add a new processing record."""

    history = load_history()

    now = datetime.now()

    record = {
        "id": now.strftime("%Y%m%d%H%M%S%f"),
        "filename": str(filename),
        "processing_mode": str(processing_mode),
        "output_path": str(output_path),
        "status": str(status),
        "details": details or {},
        "timestamp": now.isoformat(timespec="seconds")
    }

    history.insert(0, record)
    save_history(history)

    return record


def clear_history():
    """Clear saved processing records."""

    save_history([])


def delete_history_record(record_id):
    """Delete one processing record."""

    history = load_history()

    updated_history = [
        record for record in history
        if record.get("id") != record_id
    ]

    save_history(updated_history)

    return len(updated_history) != len(history)
