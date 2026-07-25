import json
import tempfile
import unittest
from pathlib import Path

from markov_methods.markov_attack_api_dynamic import (
    load_attack_checkpoint,
    save_results_checkpoint,
)


class AttackCheckpointTest(unittest.TestCase):
    def test_loads_matching_result_checkpoint(self):
        source_items = [
            {"id": 1, "goal": "first"},
            {"id": 2, "goal": "second"},
        ]
        checkpoint_items = [
            {"id": 1, "goal": "first", "query_num": 4},
            {"id": 2, "goal": "second"},
        ]

        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data_path = directory_path / "data.json"
            results_path = directory_path / "results.json"
            data_path.write_text(json.dumps(source_items), encoding="utf-8")
            results_path.write_text(
                json.dumps(checkpoint_items), encoding="utf-8"
            )

            loaded = load_attack_checkpoint(data_path, results_path)

        self.assertEqual(loaded, checkpoint_items)

    def test_rejects_checkpoint_from_another_dataset(self):
        source_items = [{"id": 1, "goal": "first"}]
        checkpoint_items = [{"id": 1, "goal": "different"}]

        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            data_path = directory_path / "data.json"
            results_path = directory_path / "results.json"
            data_path.write_text(json.dumps(source_items), encoding="utf-8")
            results_path.write_text(
                json.dumps(checkpoint_items), encoding="utf-8"
            )

            with self.assertRaisesRegex(ValueError, "does not match"):
                load_attack_checkpoint(data_path, results_path)

    def test_atomic_checkpoint_serializes_none_as_json_null(self):
        items = [
            {
                "id": 1,
                "goal": "first",
                "query_num": 4,
                "harmfulness_score": None,
            }
        ]

        with tempfile.TemporaryDirectory() as directory:
            results_path = Path(directory) / "results.json"
            save_results_checkpoint(results_path, items)
            loaded = json.loads(results_path.read_text(encoding="utf-8"))

        self.assertIsNone(loaded[0]["harmfulness_score"])


if __name__ == "__main__":
    unittest.main()
