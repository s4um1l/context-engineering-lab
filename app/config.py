import os
from dotenv import load_dotenv

load_dotenv()

def env(key: str,default: str|None=None) -> str:
    value = os.getenv(key,default)
    if not value:
        raise ValueError(f"Environment variable {key} is not set")
    return value

OLLAMA_BASE_URL = env("OLLAMA_BASE_URL", "http://ollama:11434")
OLLAMA_MODEL_MAIN = env("OLLAMA_MODEL_MAIN", "qwen2.5:7b")
OLLAMA_MODEL_FAST = env("OLLAMA_MODEL_FAST", "llama3.2:3b")
OLLAMA_EMBED_MODEL = env("OLLAMA_EMBED_MODEL", "nomic-embed-text")


OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL_MAIN = env("OPENAI_MODEL_MAIN", "gpt-4.1")
OPENAI_MODEL_FAST = env("OPENAI_MODEL_FAST", "gpt-4.1-mini")



QDRANT_URL = env("QDRANT_URL", "http://qdrant:6333")
REDIS_URL = env("REDIS_URL", "redis://redis:6379/0")


EMBEDDING_BACKEND = env("EMBEDDING_BACKEND", "ollama").lower()

MAX_INPUT_TOKENS = int(env("MAX_INPUT_TOKENS", "8000"))
MAX_RETRIEVAL_TOKENS = int(env("MAX_RETRIEVAL_TOKENS", "1600"))
MAX_MEMORY_TOKENS = int(env("MAX_MEMORY_TOKENS", "600"))
MAX_CHAT_TAIL_TOKENS = int(env("MAX_CHAT_TAIL_TOKENS", "1200"))

LOG_LEVEL = env("LOG_LEVEL", "INFO")