"""Chat models through the OpenAI Chat Completions API on Cloudflare AI Gateway or OpenRouter.
Chat Completions is the API every provider and model we tried supports (the Responses API
fails on most Workers AI models). Replies are streamed, and each one must be a JSON object."""

import json
import logging
import re
import sys
import time

from openai import OpenAI

from ..config import CFG, SECRETS, LLMConfig, Secrets
from .base import Result, Usage

# The SDK retries rate limits and 5xx errors on its own and logs each retry at INFO.
# Print those lines so a long run shows when it's being throttled.
_retry_log = logging.getLogger("openai._base_client")
_retry_log.setLevel(logging.INFO)
_retry_log.addHandler(logging.StreamHandler(sys.stderr))


class LLMClient:
    def __init__(self, cfg: LLMConfig | None = None, secrets: Secrets | None = None):
        self.cfg = cfg or CFG.llm
        secrets = secrets or SECRETS
        headers = {}
        if self.cfg.provider == "cloudflare":
            if not (secrets.cloudflare_account_id and secrets.cloudflare_api_token):
                raise ValueError("set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env")
            base_url = f"https://api.cloudflare.com/client/v4/accounts/{secrets.cloudflare_account_id}/ai/v1"
            api_key = secrets.cloudflare_api_token
            headers["cf-aig-gateway-id"] = secrets.cloudflare_gateway_id
        else:
            if not secrets.openrouter_api_key:
                raise ValueError("set OPENROUTER_API_KEY in .env")
            base_url, api_key = "https://openrouter.ai/api/v1", secrets.openrouter_api_key
        self.client = OpenAI(base_url=base_url, api_key=api_key, default_headers=headers, max_retries=6)
        self.usage = Usage()

    def chat_json(self, messages: list[dict], model: str | None = None, **params) -> Result:
        """One streamed call. `messages` are role/content dicts; the reply is parsed as JSON into `data`."""
        model = model or self.cfg.model
        if not model:
            raise ValueError('set CFG.llm.model (e.g. "@cf/openai/gpt-oss-120b") or pass model=')
        if self.cfg.temperature is not None:
            params.setdefault("temperature", self.cfg.temperature)
        if self.cfg.reasoning_effort:
            params.setdefault("reasoning_effort", self.cfg.reasoning_effort)
        start = time.perf_counter()
        stream = self.client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
            stream=True,
            stream_options={"include_usage": True},
            **params,
        )
        parts, usage = [], None
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content is not None:
                # Workers AI sometimes streams a bare number (e.g. "1") unquoted; keep it as text.
                parts.append(str(chunk.choices[0].delta.content))
            if chunk.usage:
                usage = chunk.usage
        text = "".join(parts)
        details = getattr(usage, "completion_tokens_details", None)
        result = Result(
            data=parse_json(text),
            text=text,
            tokens_in=usage.prompt_tokens if usage else 0,
            tokens_out=usage.completion_tokens if usage else 0,
            reasoning_tokens=(getattr(details, "reasoning_tokens", None) or 0) if details else 0,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        self.usage.add(result)
        return result


def parse_json(text: str) -> dict:
    """Parse model output as JSON, tolerating a markdown code fence around it."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    return json.loads(match.group(0) if match else text)
