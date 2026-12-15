"""Cloudflare's Clef Flash decision model. It answers typed questions with probabilities, not text,
so it goes through AI Gateway's /ai/run endpoint instead of the chat API."""

import time

import requests
from tqdm import tqdm

from ..config import CFG, SECRETS, ClefConfig, Secrets
from .base import Result, Usage


class ClefClient:
    def __init__(self, cfg: ClefConfig | None = None, secrets: Secrets | None = None):
        self.cfg = cfg or CFG.clef
        secrets = secrets or SECRETS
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
        self.usage = Usage()

    def ask(self, state: str, questions: dict) -> Result:
        """`data["answers"]` holds one answer per question id."""
        start = time.perf_counter()
        body = self._run({"state": state, "questions": questions})
        usage = body.get("usage") or {}
        result = Result(
            data=body,
            tokens_in=usage.get("prompt_tokens") or usage.get("input_tokens") or 0,
            tokens_out=usage.get("completion_tokens") or usage.get("output_tokens") or 0,
            latency_ms=(time.perf_counter() - start) * 1000,
        )
        self.usage.add(result)
        return result

    def _run(self, input: dict) -> dict:
        """POST {"model", "input"} and return the body without its {"result": ...} envelope."""
        for attempt in range(4):
            resp = self.session.post(self.url, json={"model": self.cfg.model, "input": input}, timeout=120)
            if resp.status_code in (429, 500, 502, 503) and attempt < 3:
                tqdm.write(f"clef: HTTP {resp.status_code}, retry {attempt + 1} of 3 in {2**attempt}s")
                time.sleep(2**attempt)
                continue
            payload = resp.json()
            if not resp.ok or payload.get("success") is False:
                raise RuntimeError(f"Clef failed ({resp.status_code}): {payload.get('errors', payload)}")
            return payload.get("result", payload)
        raise RuntimeError("Clef kept failing")
