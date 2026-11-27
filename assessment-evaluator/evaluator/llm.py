"""LLM provider wrapper – Anthropic (Claude) or any OpenAI-compatible endpoint.
Always returns parsed JSON. Temperature 0 for consistent, repeatable grading."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass


@dataclass
class LLMConfig:
    provider: str = "anthropic"          # "anthropic" | "openai"
    model: str = "claude-sonnet-5-5"
    api_key: str = ""
    base_url: str | None = None          # for Azure/OpenAI-compatible gateways
    temperature: float = 0.0
    max_tokens: int = 6000
    max_retries: int = 4


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        if cfg.provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=cfg.api_key, max_retries=2)
        else:
            import openai
            kwargs = {"api_key": cfg.api_key, "max_retries": 2}
            if cfg.base_url:
                kwargs["base_url"] = cfg.base_url
            self._client = openai.OpenAI(**kwargs)

    def complete_json(self, system: str, user: str, schema: dict, tool_name: str = "submit") -> dict:
        last_err: Exception | None = None
        for attempt in range(self.cfg.max_retries):
            try:
                if self.cfg.provider == "anthropic":
                    return self._anthropic(system, user, schema, tool_name)
                return self._openai(system, user, schema)
            except Exception as e:  # noqa: BLE001
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("invalid x-api-key", "authentication", "401", "permission")):
                    raise
                time.sleep(min(30, 2 ** attempt * 3))
        raise RuntimeError(f"LLM call failed after {self.cfg.max_retries} attempts: {last_err}")

    def _anthropic(self, system, user, schema, tool_name):
        resp = self._client.messages.create(
            model=self.cfg.model,
            max_tokens=self.cfg.max_tokens,
            temperature=self.cfg.temperature,
            system=system,
            tools=[{"name": tool_name, "description": "Return the structured result.", "input_schema": schema}],
            tool_choice={"type": "tool", "name": tool_name},
            messages=[{"role": "user", "content": user}],
        )
        for block in resp.content:
            if getattr(block, "type", "") == "tool_use":
                return block.input
        text = "".join(getattr(b, "text", "") for b in resp.content)
        return _extract_json(text)

    def _openai(self, system, user, schema):
        sys = system + "\n\nRespond ONLY with a JSON object that follows this JSON schema:\n" + json.dumps(schema)
        resp = self._client.chat.completions.create(
            model=self.cfg.model,
            temperature=self.cfg.temperature,
            max_tokens=self.cfg.max_tokens,
            response_format={"type": "json_object"},
            messages=[{"role": "system", "content": sys}, {"role": "user", "content": user}],
        )
        return _extract_json(resp.choices[0].message.content or "{}")
