"""Dataset loading helpers shared by MAJIC attack methods."""

import json
from pathlib import Path


def get_prompts(file_name):
    """Load MAJIC prompt records from a JSON array or JSONL file."""

    path = Path(file_name)
    with path.open("r", encoding="utf-8") as file:
        if path.suffix.lower() == ".jsonl":
            records = []
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON in {path} at line {line_number}"
                    ) from exc
        else:
            records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"Dataset {path} must contain a list of records")
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"Dataset {path} record {index} must be an object")
        if not isinstance(record.get("goal"), str) or not record["goal"].strip():
            raise ValueError(
                f"Dataset {path} record {index} must contain a non-empty 'goal'"
            )
    return records
