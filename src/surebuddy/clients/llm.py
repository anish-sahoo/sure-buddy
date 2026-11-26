"""Chat models through Cloudflare AI Gateway or OpenRouter. Each reply must be a JSON object."""

import json
import re
import time

from openai import OpenAI

from ..config import CFG, SECRETS, LLMConfig, Secrets
from .base import Result, Usage
from .cloudflare import CloudflareAI, token_counts


class LLMClient:
    def __init__(self, cfg: LLMConfig | None = None, secrets: Secrets | None = None):
        self.cfg = cfg or CFG.llm
        secrets = secrets or SECRETS
        if self.cfg.provider == "cloudflare":
            self.cloudflare = CloudflareAI(secrets)
        else:
            if not secrets.openrouter_api_key:
                raise ValueError("set OPENROUTER_API_KEY in .env")
            self.openrouter = OpenAI(
                base_url="https://openrouter.ai/api/v1", api_key=secrets.openrouter_api_key, max_retries=3
            )
        self.usage = Usage()

    def chat_json(self, messages: list[dict], model: str | None = None, **params) -> Result:
        """One chat call. The reply is parsed as JSON into `data`."""
        model = model or self.cfg.model
        if not model:
            raise ValueError("set CFG.llm.model or pass model=")
        request = {"messages": messages, "temperature": self.cfg.temperature, **params}
        start = time.perf_counter()
        text, tokens_in, tokens_out = self._call(model, request)
        result = Result(
            data=parse_json(text),
            text=text,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        self.usage.add(result)
        return result

    def _call(self, model: str, request: dict) -> tuple[str, int, int]:
        request = {**request, "response_format": {"type": "json_object"}}
        if self.cfg.provider == "cloudflare":
            body = self.cloudflare.run(model, request)
            # Third-party models answer OpenAI-style; Workers AI models with {"response": ...}.
            text = body["choices"][0]["message"]["content"] if "choices" in body else body.get("response", "")
            if isinstance(text, dict):
                text = json.dumps(text)
            return text, *token_counts(body.get("usage"))
        resp = self.openrouter.chat.completions.create(model=model, **request)
        usage = resp.usage
        return (
            resp.choices[0].message.content or "",
            usage.prompt_tokens if usage else 0,
            usage.completion_tokens if usage else 0,
        )


def parse_json(text: str) -> dict:
    """Parse model output as JSON, tolerating a markdown code fence around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0) if match else text)
