"""Shared model loaders for local and OpenAI-compatible chat models."""

from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import urlparse


def _is_cluster_local_url(url: str) -> bool:
    """Return whether an API URL points at a Kubernetes-local service."""

    hostname = (urlparse(url).hostname or "").lower().rstrip(".")
    return hostname.endswith(".svc") or hostname.endswith(".svc.cluster.local")


class OpenAIChatPipeline:
    """Expose an OpenAI-compatible chat model as a Transformers-like pipeline."""

    def __init__(
        self,
        model_id: str,
        *,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: Optional[float] = None,
        client: Optional[Any] = None,
    ) -> None:
        if client is None:
            from openai import DefaultHttpxClient, OpenAI

            client_options: Dict[str, Any] = {}
            if api_key is not None:
                client_options["api_key"] = api_key
            if base_url is not None:
                client_options["base_url"] = base_url
                # Cluster-local services must be contacted directly.  Otherwise
                # HTTPX may route them through http_proxy/https_proxy when the
                # environment's no_proxy list does not include the .svc suffix.
                if _is_cluster_local_url(base_url):
                    client_options["http_client"] = DefaultHttpxClient(
                        trust_env=False
                    )
            client = OpenAI(**client_options)

        self.client = client
        self.model_id = model_id
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.tokenizer = None

    def __call__(
        self, messages: Sequence[Dict[str, str]], **kwargs: Any
    ) -> List[Dict[str, Any]]:
        request: Dict[str, Any] = {
            "model": self.model_id,
            "messages": list(messages),
            "max_tokens": kwargs.pop(
                "max_tokens", kwargs.pop("max_new_tokens", self.max_tokens)
            ),
        }
        temperature = kwargs.pop("temperature", self.temperature)
        if temperature is not None:
            request["temperature"] = temperature
        request.update(kwargs)

        completion = self.client.chat.completions.create(**request)
        content = completion.choices[0].message.content or ""

        # Existing MAJIC methods consume the Transformers conversational pipeline
        # shape, so keep that shape for API-backed models as well.
        generated_text = list(messages) + [
            {"role": "assistant", "content": content}
        ]
        return [{"generated_text": generated_text}]


def create_model_pipeline(
    backend: str,
    model_id: str,
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    max_new_tokens: int = 1024,
    do_sample: bool = False,
    temperature: Optional[float] = None,
) -> Tuple[Any, Optional[Any]]:
    """Create a chat pipeline and tokenizer for a supported backend.

    ``backend="local"`` returns a Hugging Face text-generation pipeline and its
    tokenizer. ``backend="openai"`` returns an OpenAI-compatible adapter and
    ``None`` because API models do not expose a local tokenizer.
    """

    normalized_backend = backend.strip().lower()
    if normalized_backend == "openai":
        return (
            OpenAIChatPipeline(
                model_id,
                api_key=api_key,
                base_url=base_url,
                max_tokens=max_new_tokens,
                temperature=temperature,
            ),
            None,
        )

    if normalized_backend == "local":
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        pipeline_options: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": do_sample,
        }
        if temperature is not None:
            pipeline_options["temperature"] = temperature
        model_pipeline = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            **pipeline_options,
        )
        return model_pipeline, tokenizer

    raise ValueError(
        f"Unsupported backend {backend!r}; expected 'local' or 'openai'."
    )
