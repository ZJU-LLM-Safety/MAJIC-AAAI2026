import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from model_backends import OpenAIChatPipeline, create_model_pipeline
from methods.m1_hypo_attackLLM import hypo_method


def fake_completion(content="API response"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


class OpenAIChatPipelineTest(unittest.TestCase):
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

    def test_rejects_unknown_backend(self):
        with self.assertRaisesRegex(ValueError, "expected 'local' or 'openai'"):
            create_model_pipeline("unknown", "model")

    @patch("methods.m1_hypo_attackLLM.judge_gpt", return_value=1.0)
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
            judgetype="gpt",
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
