import json, time
from dataclasses import dataclass, asdict
from pathlib import Path
from src.retrieval import HybridRetriever
from src.generation import generate_answer

@dataclass
class QueryLog:
    query: str
    retrieval_latency_ms: float
    generation_latency_ms: float
    total_latency_ms: float
    num_chunks_retrieved: int
    prompt_tokens: int
    completion_tokens: int
    blocked: bool
    estimated_cost_usd: float = 0.0

class RAGPipeline:
    def __init__(self, log_path="logs/queries.jsonl"):
        self.retriever = HybridRetriever()
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
    def _log(self, entry):
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(entry), ensure_ascii=False) + "\n")
    def answer(self, query):
        t0 = time.perf_counter()
        chunks = self.retriever.retrieve(query)
        t1 = time.perf_counter()
        result = generate_answer(query, chunks)
        t2 = time.perf_counter()
        self._log(QueryLog(
            query=query,
            retrieval_latency_ms=(t1 - t0) * 1000,
            generation_latency_ms=(t2 - t1) * 1000,
            total_latency_ms=(t2 - t0) * 1000,
            num_chunks_retrieved=len(chunks),
            prompt_tokens=result.prompt_tokens,
            completion_tokens=result.completion_tokens,
            blocked=result.blocked,
        ))
        return result