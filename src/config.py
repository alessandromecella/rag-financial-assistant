import os
from dataclasses import dataclass
from dotenv import load_dotenv
 
load_dotenv()
 
@dataclass(frozen=True)
class Settings:
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    embedding_dim: int = 384
 
    ollama_base_url: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434/v1")
    llm_model: str = os.getenv("LLM_MODEL", "llama3")
 
    chunk_size: int = 800
    chunk_overlap: int = 150
 
    vector_top_k: int = 20
    bm25_top_k: int = 20
    rerank_top_k: int = 5
    hybrid_alpha: float = 0.5
    query_expansion_variants: int = 2
 
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
 
    qdrant_url: str = os.getenv("QDRANT_URL", "http://127.0.0.1:6333")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    collection_name: str = "docs_finanza"
 
settings = Settings()
 