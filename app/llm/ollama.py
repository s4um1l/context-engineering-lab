from __future__ import annotations
from typing import List, Dict
import httpx
from app.llm.base import LLM, LLMResult
from app.context_engineering.tokens import count_tokens

class OllamaLLM(LLM):
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    async def complete(self, messages: List[Dict[str, str]], model: str, max_tokens: int=800) -> LLMResult:
        # Ollama chat API
        async with httpx.AsyncClient(timeout=120) as client:
            # Try the model as-is first, then try variations if it fails
            models_to_try = [model]
            
            # If model ends with -instruct, also try without it
            if model.endswith("-instruct"):
                models_to_try.append(model.replace("-instruct", ""))
            # If model doesn't have -instruct but we're looking for an instruct model, try with it
            elif ":instruct" not in model and ":" in model:
                models_to_try.append(model + "-instruct")
            
            last_error = None
            for model_to_try in models_to_try:
                try:
                    r = await client.post(
                        f"{self.base_url}/api/chat",
                        json={
                            "model": model_to_try, 
                            "messages": messages, 
                            "options": {"num_predict": max_tokens},
                            "stream": False  # Disable streaming to get single JSON response
                        },
                    )
                    r.raise_for_status()
                    data = r.json()
                    # Success - use this model
                    model = model_to_try
                    break
                except httpx.HTTPStatusError as e:
                    last_error = e
                    if e.response.status_code == 404:
                        # Try next variation
                        continue
                    elif e.response.status_code == 500:
                        # Server error - might be model loading issue
                        raise RuntimeError(
                            f"Ollama server error (500) for model '{model_to_try}'. "
                            f"The model might be corrupted or incompatible. "
                            f"Try: docker compose exec ollama ollama pull {model_to_try}"
                        ) from e
                    raise
            
            # If all variations failed
            if last_error and last_error.response.status_code == 404:
                raise RuntimeError(
                    f"Model '{model}' not found in Ollama (tried variations: {', '.join(models_to_try)}).\n"
                    f"Please pull it first: docker compose exec ollama ollama pull {model}\n"
                    f"Or check available models: docker compose exec ollama ollama list"
                ) from last_error
            
            if last_error:
                raise last_error
                
        text = data.get("message", {}).get("content", "")
        if not text:
            # Check if response has error
            if "error" in data:
                raise RuntimeError(f"Ollama API error: {data['error']}")
            raise RuntimeError(f"Empty response from Ollama. Response: {data}")
        joined = "\n".join([m["content"] for m in messages])
        return LLMResult(text=text, usage={"input_tokens": count_tokens(joined), "output_tokens": count_tokens(text)})

    async def embed(self, texts: List[str], model: str) -> List[List[float]]:
        async with httpx.AsyncClient(timeout=60) as client:
            vecs=[]
            for t in texts:
                # Ollama embed API uses "input" parameter, not "prompt"
                r = await client.post(f"{self.base_url}/api/embed", json={"model": model, "input": t})
                r.raise_for_status()
                data = r.json()
                
                # Debug: log the response structure for first text
                if len(vecs) == 0:
                    import json
                    print(f"DEBUG: Ollama embed response keys: {list(data.keys())}")
                    print(f"DEBUG: Ollama embed response sample: {json.dumps({k: (str(v)[:100] if isinstance(v, (list, dict)) else v) for k, v in data.items()}, indent=2)}")
                
                # Ollama embed API returns {"embedding": [float, ...]}
                embedding = data.get("embedding", [])
                
                # If still empty, check if it's nested or has different structure
                if not embedding:
                    # Some models might return it differently
                    if "embeddings" in data:
                        embeddings_list = data["embeddings"]
                        if isinstance(embeddings_list, list) and len(embeddings_list) > 0:
                            embedding = embeddings_list[0] if isinstance(embeddings_list[0], list) else embeddings_list
                
                if not embedding or len(embedding) == 0:
                    raise ValueError(
                        f"Empty embedding returned from Ollama for text: {t[:50]}...\n"
                        f"Response data: {data}\n"
                        f"Model: {model}\n"
                        f"Check that the model '{model}' is an embedding model and is properly loaded in Ollama."
                    )
                vecs.append(embedding)
            return vecs
