from __future__ import annotations

import asyncio
import json
from typing import Any, Protocol
from nexusai.core.config import Settings


class LLMClient(Protocol):
    provider: str
    async def complete_json(self, system: str, prompt: str) -> dict[str, Any]: ...
    async def complete_text(self, system: str, prompt: str) -> str: ...


class MistralClient:
    provider = "mistral"

    def __init__(self, api_key: str, model: str):
        try:
            from mistralai import Mistral
        except ImportError:
            from mistralai.client import Mistral

        self.client = Mistral(api_key=api_key)
        self.model = model

    async def complete_json(self, system: str, prompt: str) -> dict[str, Any]:
        response = await self._complete(system, prompt, response_format={"type": "json_object"})
        return parse_json_object(_message_content(response))

    async def complete_text(self, system: str, prompt: str) -> str:
        response = await self._complete(system, prompt)
        return _message_content(response)

    async def _complete(self, system: str, prompt: str, response_format: dict[str, str] | None = None) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        }
        if response_format:
            kwargs["response_format"] = response_format
            
        max_retries = 3
        for attempt in range(max_retries):
            try:
                if hasattr(self.client.chat, "complete_async"):
                    return await self.client.chat.complete_async(**kwargs)
                return await asyncio.to_thread(self.client.chat.complete, **kwargs)
            except Exception as e:
                err_msg = str(e).lower()
                is_retryable = any(code in err_msg for code in ("429", "500", "503", "timeout", "connection"))
                if is_retryable and attempt < max_retries - 1:
                    import random
                    if "429" in err_msg:
                        wait_time = (5 ** (attempt + 1)) + random.uniform(2.0, 5.0)
                    else:
                        wait_time = (2 ** (attempt + 1)) + random.uniform(0.5, 1.5)
                    await asyncio.sleep(wait_time)
                    continue
                raise e


def parse_json_object(content: str) -> dict[str, Any] | list[Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start_obj = content.find("{")
        end_obj = content.rfind("}")
        if start_obj >= 0 and end_obj > start_obj:
            return json.loads(content[start_obj : end_obj + 1])
        raise


def _message_content(response: Any) -> str:
    content = response.choices[0].message.content or ""
    return str(content)


def build_llm_client(settings: Settings) -> LLMClient:
    return MistralClient(settings.mistral_api_key, settings.mistral_model)
