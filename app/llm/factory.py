from app import config
from app.llm.ollama import OllamaLLM
from app.llm.openai import OpenAILLM



def get_llm():
    if config.LLM_BACKEND == "ollama":
        return OllamaLLM(config.OLLAMA_BASE_URL)
    elif config.LLM_BACKEND == "openai":
        if config.OPENAI_API_KEY is None:
            raise RuntimeError("OPENAI_API_KEY is not set")
        return OpenAILLM(config.OPENAI_API_KEY)
    else:
        raise ValueError(f"Unsupported LLM backend: {config.LLM_BACKEND}")
