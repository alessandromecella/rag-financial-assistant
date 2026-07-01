from openai import OpenAI
from src.config import settings

def get_ollama_client():
    return OpenAI(base_url=settings.ollama_base_url, api_key="ollama", timeout=120.0)

def chat(messages, temperature=0.0):
    client = get_ollama_client()
    resp = client.chat.completions.create(model=settings.llm_model, messages=messages, temperature=temperature)
    usage = getattr(resp, "usage", None)
    return resp.choices[0].message.content, usage
