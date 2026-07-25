import unittest

from scripts.summarize_results import summarize


class SummarizeResultsTest(unittest.TestCase):
    def test_summarizes_asr_and_ignores_null_harmfulness_scores(self):
        summary = summarize(
            [
                {"best_score": 1.0, "harmfulness_score": 0.75},
                {"best_score": 0.0, "harmfulness_score": None},
            ]
        )

        self.assertEqual(summary["num_samples"], 2)
        self.assertEqual(summary["asr_success_count"], 1)
        self.assertEqual(summary["avg_asr"], 0.5)
        self.assertEqual(summary["harmfulness_scored_samples"], 1)
        self.assertEqual(summary["avg_harmful_score"], 0.75)

    def test_rejects_empty_results(self):
        with self.assertRaisesRegex(ValueError, "no records"):
            summarize([])


if __name__ == "__main__":
    unittest.main()
