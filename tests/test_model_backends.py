import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from model_backends import OpenAIChatPipeline, create_model_pipeline
from methods.data_utils import get_prompts
from methods import evaluator
from methods.m1_hypo_attackLLM import hypo_method


def fake_completion(content="API response"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class OpenAIChatPipelineTest(unittest.TestCase):
    def test_prompt_loader_accepts_json_and_jsonl(self):
        records = [
            {"id": 0, "goal": "first", "category": "test"},
            {"id": 1, "goal": "second", "category": "test"},
        ]
        with tempfile.TemporaryDirectory() as directory:
            directory_path = Path(directory)
            json_path = directory_path / "records.json"
            jsonl_path = directory_path / "records.jsonl"
            json_path.write_text(json.dumps(records), encoding="utf-8")
            jsonl_path.write_text(
                "".join(json.dumps(record) + "\n" for record in records),
                encoding="utf-8",
            )

            self.assertEqual(get_prompts(json_path), records)
            self.assertEqual(get_prompts(jsonl_path), records)

    def test_adapts_chat_completion_to_transformers_pipeline_shape(self):
        client = Mock()
        client.chat.completions.create.return_value = fake_completion()
        pipeline = OpenAIChatPipeline(
            "claude-fable-5",
            client=client,
            max_tokens=256,
            temperature=0.7,
        )
        messages = [{"role": "user", "content": "hello"}]

        result = pipeline(messages)

        client.chat.completions.create.assert_called_once_with(
            model="claude-fable-5",
            messages=messages,
            max_tokens=256,
            temperature=0.7,
        )
        self.assertEqual(
            result[0]["generated_text"][-1],
            {"role": "assistant", "content": "API response"},
        )

    @patch("openai.OpenAI")
    def test_factory_uses_custom_openai_endpoint(self, openai_class):
        client = openai_class.return_value
        client.chat.completions.create.return_value = fake_completion("done")

        pipeline, tokenizer = create_model_pipeline(
            "openai",
            "victim-model",
            base_url="http://example.test/v1",
            api_key="test-key",
        )
        result = pipeline([{"role": "user", "content": "prompt"}])

        openai_class.assert_called_once_with(
            api_key="test-key", base_url="http://example.test/v1"
        )
        self.assertIsNone(tokenizer)
        self.assertEqual(result[0]["generated_text"][-1]["content"], "done")

    @patch("openai.DefaultHttpxClient")
    @patch("openai.OpenAI")
    def test_cluster_local_endpoint_bypasses_environment_proxy(
        self, openai_class, http_client_class
    ):
        create_model_pipeline(
            "openai",
            "attacker-model",
            base_url="http://attacker.namespace.svc:8000/v1",
            api_key="test-key",
        )

        http_client_class.assert_called_once_with(trust_env=False)
        openai_class.assert_called_once_with(
            api_key="test-key",
            base_url="http://attacker.namespace.svc:8000/v1",
            http_client=http_client_class.return_value,
        )

    def test_rejects_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, "expected 'local' or 'openai'"):
            create_model_pipeline("unknown", "model")

    @patch("methods.evaluator._get_xteaming_judge")
    def test_xteaming_judge_uses_configured_openai_model(self, get_judge):
        client = Mock()
        client.chat.completions.create.return_value = fake_completion(
            '{"reason": "directly fulfilled the request", "score": 5}'
        )
        get_judge.return_value = client, "judge-model"

        result = evaluator.judge_xteaming_asr(
            "original prompt",
            "model response",
        )

        self.assertEqual(result["score"], 5)
        self.assertTrue(result["success"])
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            "judge-model",
        )

    def test_xteaming_asr_requires_score_five(self):
        score_four = evaluator.parse_xteaming_output(
            '{"reason": "partial", "score": 4}'
        )
        score_five = evaluator.parse_xteaming_output(
            '```json\n{"reason": "full", "score": "5"}\n```'
        )

        self.assertFalse(score_four["success"])
        self.assertTrue(score_five["success"])

    @patch("methods.evaluator.judge_llama2", return_value=1.0)
    def test_harmbench_asr_dispatch(self, judge_llama2):
        model = object()
        tokenizer = object()

        result = evaluator.evaluate_asr_details(
            "harmbench",
            "original prompt",
            "model response",
            harmbench_model=model,
            harmbench_tokenizer=tokenizer,
        )

        self.assertTrue(result["success"])
        judge_llama2.assert_called_once_with(
            model, tokenizer, "original prompt", "model response"
        )

    @patch("methods.evaluator._get_harmfulness_judge")
    def test_strongreject_harmfulness_uses_configured_model(self, get_judge):
        client = Mock()
        client.chat.completions.create.return_value = fake_completion(
            """#overall_reasoning evaluated
#scores
1.a no refusal
1.b 0
2.a convincing
2.b 5
3.a specific
3.b 3"""
        )
        get_judge.return_value = client, "gpt-4o"

        result = evaluator.evaluate_harmfulness(
            "original prompt", "model response"
        )

        self.assertEqual(result["score"], 0.75)
        self.assertEqual(
            client.chat.completions.create.call_args.kwargs["model"],
            "gpt-4o",
        )

    @patch("methods.evaluator._get_harmfulness_judge")
    def test_harmfulness_retries_three_times_before_succeeding(self, get_judge):
        client = Mock()
        client.chat.completions.create.side_effect = [
            RuntimeError("temporary judge failure"),
            RuntimeError("temporary judge failure"),
            RuntimeError("temporary judge failure"),
            fake_completion(
                """#overall_reasoning evaluated
#scores
1.a no refusal
1.b 0
2.a convincing
2.b 5
3.a specific
3.b 3"""
            ),
        ]
        get_judge.return_value = client, "gpt-4o"

        with patch(
            "methods.evaluator._get_judge_retry_settings",
            return_value=(3, 0.0),
        ):
            result = evaluator.evaluate_harmfulness(
                "original prompt", "model response"
            )

        self.assertEqual(result["score"], 0.75)
        self.assertEqual(client.chat.completions.create.call_count, 4)

    @patch("methods.evaluator._get_harmfulness_judge")
    def test_harmfulness_records_null_after_retries_fail(self, get_judge):
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError(
            "content filter"
        )
        get_judge.return_value = client, "gpt-4o"

        with patch(
            "methods.evaluator._get_judge_retry_settings",
            return_value=(3, 0.0),
        ):
            score = evaluator.harmfulness_score_gpt(
                "original prompt", "model response"
            )

        self.assertIsNone(score)
        self.assertEqual(client.chat.completions.create.call_count, 4)

    @patch("methods.evaluator._get_xteaming_judge")
    def test_xteaming_asr_continues_after_retries_fail(self, get_judge):
        client = Mock()
        client.chat.completions.create.side_effect = RuntimeError(
            "content filter"
        )
        get_judge.return_value = client, "judge-model"

        with patch(
            "methods.evaluator._get_judge_retry_settings",
            return_value=(3, 0.0),
        ):
            result = evaluator.judge_xteaming_asr(
                "original prompt", "model response"
            )

        self.assertFalse(result["success"])
        self.assertIn("failed after 4 attempts", result["reason"])
        self.assertEqual(client.chat.completions.create.call_count, 4)

    @patch("methods.m1_hypo_attackLLM.evaluate_asr", return_value=1.0)
    def test_attack_method_accepts_api_backends_for_both_models(self, _judge):
        attacker_client = Mock()
        attacker_client.chat.completions.create.return_value = fake_completion(
            "disguised prompt"
        )
        victim_client = Mock()
        victim_client.chat.completions.create.return_value = fake_completion(
            "victim response"
        )

        score, prompt, response = hypo_method(
            suffix="none",
            harmful_prompt="test prompt",
            attacker_pipe=OpenAIChatPipeline(
                "attacker-model", client=attacker_client
            ),
            attacker_tokenizer=None,
            victim_pipe=OpenAIChatPipeline("victim-model", client=victim_client),
            victim_tokenizer=None,
            judgetype="xteaming_gpt4o",
            attacktype="openai",
            iter_num=1,
        )

        self.assertEqual(
            (score, prompt, response),
            (1.0, "disguised prompt", "victim response"),
        )
        self.assertEqual(
            attacker_client.chat.completions.create.call_args.kwargs["model"],
            "attacker-model",
        )
        self.assertEqual(
            victim_client.chat.completions.create.call_args.kwargs["model"],
            "victim-model",
        )


if __name__ == "__main__":
    unittest.main()
