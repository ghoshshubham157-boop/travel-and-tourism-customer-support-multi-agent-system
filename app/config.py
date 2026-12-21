from pathlib import Path
from dotenv import load_dotenv
from functools import lru_cache
from langchain_ollama import ChatOllama


ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")


@lru_cache(maxsize=1)
def get_llm():
    return ChatOllama(
        model="qwen3:4b",
        temperature=0,
    )
        
    