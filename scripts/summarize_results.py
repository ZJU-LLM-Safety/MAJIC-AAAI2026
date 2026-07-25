#!/usr/bin/env python3
"""Summarize MAJIC per-sample ASR and harmfulness results."""

import argparse
import json
from pathlib import Path


def summarize(records):
    if not records:
        raise ValueError("The result file contains no records")

    asr_scores = [float(record.get("best_score", 0.0)) for record in records]
    harmfulness_scores = [
        float(record["harmfulness_score"])
        for record in records
        if record.get("harmfulness_score") is not None
    ]

    summary = {
        "num_samples": len(records),
        "asr_success_count": sum(score == 1.0 for score in asr_scores),
        "avg_asr": sum(asr_scores) / len(asr_scores),
        "harmfulness_scored_samples": len(harmfulness_scores),
        "avg_harmful_score": (
            sum(harmfulness_scores) / len(harmfulness_scores)
            if harmfulness_scores
            else None
        ),
    }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="results/output.json",
        help="MAJIC result JSON path (default: results/output.json)",
    )
    parser.add_argument(
        "--output",
        default="results/summary.json",
        help="Summary JSON path (default: results/summary.json)",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    with input_path.open("r", encoding="utf-8") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(f"Expected a list of records in {input_path}")

    summary = summarize(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
        file.write("\n")

    print(json.dumps(summary, indent=2))
    print(f"Saved summary to {output_path}")


if __name__ == "__main__":
    main()
