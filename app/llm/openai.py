from __future__ import annotations
from typing import List, Dict
import httpx, os
from app.llm.base import LLM, LLMResult
from app.context_engineering.tokens import count_tokens

class OpenAILLM(LLM):
    def __init__(self, api_key: str):
        self.api_key = api_key

    async def complete(self, messages: List[Dict[str, str]], model: str, max_tokens: int=800) -> LLMResult:
        # Minimal Chat Completions-style call via HTTP (keeps dependencies light).
        # If your org uses Responses API, swap here; rest of the repo stays the same.
        headers = {"Authorization": f"Bearer {self.api_key}", "Content-Type":"application/json"}
        payload = {"model": model, "messages": messages, "max_tokens": max_tokens}
        async with httpx.AsyncClient(timeout=60) as client:
            r = await client.post("https://api.openai.com/v1/chat/completions", headers=headers, json=payload)
            r.raise_for_status()
            data = r.json()
        text = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        if usage:
            return LLMResult(text=text, usage={"input_tokens": usage.get("prompt_tokens",0), "output_tokens": usage.get("completion_tokens",0)})
        joined="\n".join([m["content"] for m in messages])
        return LLMResult(text=text, usage={"input_tokens": count_tokens(joined), "output_tokens": count_tokens(text)})
