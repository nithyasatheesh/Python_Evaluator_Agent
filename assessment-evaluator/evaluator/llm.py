"""LLM provider wrapper – Anthropic (Claude) or any OpenAI-compatible endpoint.
Always returns parsed JSON that follows the given schema. Temperature 0 where supported."""
from __future__ import annotations

import copy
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
    max_tokens: int = 12000
    max_retries: int = 4


def _extract_json(text: str) -> dict:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.S)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            return json.loads(text[start:end + 1])
        raise


def to_strict_schema(schema: dict) -> dict:
    """OpenAI strict structured outputs: every object needs additionalProperties=false
    and all properties listed as required."""
    s = copy.deepcopy(schema)

    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(s)
    return s


class LLMClient:
    def __init__(self, cfg: LLMConfig):
        self.cfg = cfg
        self._no_temperature = False
        self._schema_mode = "json_schema"     # downgraded to json_object if the endpoint rejects it
        self._legacy_max_tokens = False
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
                return self._openai(system, user, schema, tool_name)
            except Exception as e:  # noqa: BLE001
                last_err = e
                msg = str(e).lower()
                if any(k in msg for k in ("invalid x-api-key", "incorrect api key", "invalid api key",
                                          "authentication", "401", "permission")):
                    raise
                # adapt to model/endpoint capabilities, then retry immediately
                if "temperature" in msg and not self._no_temperature:
                    self._no_temperature = True
                    continue
                if "max_tokens" in msg and "max_completion_tokens" in msg:
                    self._legacy_max_tokens = not self._legacy_max_tokens
                    continue
                if ("json_schema" in msg or "response_format" in msg or "schema" in msg) \
                        and self._schema_mode == "json_schema":
                    self._schema_mode = "json_object"
                    continue
                time.sleep(min(30, 2 ** attempt * 3))
        raise RuntimeError(f"LLM call failed after {self.cfg.max_retries} attempts: {last_err}")

    # ------------------------------------------------------------ Anthropic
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

    # ------------------------------------------------------------ OpenAI / compatible
    def _openai(self, system, user, schema, tool_name):
        if self._schema_mode == "json_schema":
            sys = system
            response_format = {"type": "json_schema",
                               "json_schema": {"name": tool_name, "strict": True,
                                               "schema": to_strict_schema(schema)}}
        else:
            sys = (system + "\n\nRespond ONLY with one JSON object that follows this JSON schema exactly "
                   "(same keys, numbers as plain numbers):\n" + json.dumps(schema))
            response_format = {"type": "json_object"}
        kwargs = {
            "model": self.cfg.model,
            "response_format": response_format,
            "messages": [{"role": "system", "content": sys}, {"role": "user", "content": user}],
        }
        if not self._no_temperature:
            kwargs["temperature"] = self.cfg.temperature
        if self._legacy_max_tokens:
            kwargs["max_tokens"] = self.cfg.max_tokens
        else:
            kwargs["max_completion_tokens"] = self.cfg.max_tokens
        resp = self._client.chat.completions.create(**kwargs)
        choice = resp.choices[0]
        if getattr(choice, "finish_reason", "") == "length":
            raise RuntimeError("Model output was cut off (finish_reason=length) – retrying.")
        msg = choice.message
        if getattr(msg, "refusal", None):
            raise RuntimeError(f"Model refused: {msg.refusal}")
        return _extract_json(msg.content or "{}")
