from dataclasses import dataclass


@dataclass
class LLMResult:
    text: str
    usage: dict[str, int]

class LLM:
    async def complete(self, messages:list[dict[str, str]], model:str, max_tokens:int=1000) -> LLMResult:
        raise NotImplementedError