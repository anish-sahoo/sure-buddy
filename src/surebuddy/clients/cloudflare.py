"""Cloudflare AI Gateway's REST endpoint, shared by the LLM and Clef clients.

Every model, third-party (e.g. "openai/gpt-4.1") or Workers AI (e.g. "@cf/cloudflare/clef-flash"),
is called the same way: POST /ai/run with {"model": ..., "input": {...}}.
"""

import time

import requests

from ..config import Secrets


class CloudflareAI:
    def __init__(self, secrets: Secrets):
        if not (secrets.cloudflare_account_id and secrets.cloudflare_api_token):
            raise ValueError("set CLOUDFLARE_ACCOUNT_ID and CLOUDFLARE_API_TOKEN in .env")
        self.url = f"https://api.cloudflare.com/client/v4/accounts/{secrets.cloudflare_account_id}/ai/run"
        self.session = requests.Session()
        self.session.headers.update(
            {
                "Authorization": f"Bearer {secrets.cloudflare_api_token}",
                "cf-aig-gateway-id": secrets.cloudflare_gateway_id,
            }
        )

    def run(self, model: str, input: dict) -> dict:
        """Call a model and return the response body without the {"result": ...} envelope."""
        for attempt in range(4):
            resp = self.session.post(self.url, json={"model": model, "input": input}, timeout=120)
            if resp.status_code in (429, 500, 502, 503) and attempt < 3:
                time.sleep(2**attempt)
                continue
            payload = resp.json()
            if not resp.ok or payload.get("success") is False:
                raise RuntimeError(f"{model} failed ({resp.status_code}): {payload.get('errors', payload)}")
            return payload.get("result", payload)
        raise RuntimeError(f"{model} kept failing")


def token_counts(usage: dict | None) -> tuple[int, int]:
    """(input, output) tokens from a usage block, whichever naming the model uses."""
    usage = usage or {}
    tokens_in = usage.get("prompt_tokens") or usage.get("input_tokens") or 0
    tokens_out = usage.get("completion_tokens") or usage.get("output_tokens") or 0
    return tokens_in, tokens_out
