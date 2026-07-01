import asyncio, json
from datetime import datetime
from pathlib import Path
from openai import AsyncOpenAI
from ragas.llms import llm_factory
from ragas.embeddings import HuggingFaceEmbeddings
from ragas.metrics.collections import Faithfulness, ContextPrecision, ContextRecall
try:
    from ragas.metrics.collections import AnswerRelevancy as ResponseRelevancy
except ImportError:
    from ragas.metrics.collections import ResponseRelevancy

from src.config import settings
from src.pipeline import RAGPipeline

_BASE_DIR = Path(__file__).resolve().parent

def load_eval_dataset(path=None):
    path = path or _BASE_DIR / "eval_dataset.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)

def build_judge():
    client = AsyncOpenAI(base_url=settings.ollama_base_url, api_key="ollama")
    return llm_factory(settings.llm_model, client=client)

def build_embeddings():
    return HuggingFaceEmbeddings(model=settings.embedding_model)

async def score_item(item, pipeline, llm, embeddings):
    result = pipeline.answer(item["question"])
    contexts = [c.text for c in result.sources]

    if result.blocked or not contexts:
        return {
            "question": item["question"],
            "blocked": True,
            "answer": result.text,
            "contexts": contexts,
            "faithfulness": None,
            "answer_relevancy": None,
            "context_precision": None,
            "context_recall": None,
        }

    faithfulness = Faithfulness(llm=llm)
    relevancy = ResponseRelevancy(llm=llm, embeddings=embeddings)
    precision = ContextPrecision(llm=llm)
    recall = ContextRecall(llm=llm)

    f = await faithfulness.ascore(user_input=item["question"], response=result.text, retrieved_contexts=contexts)
    r = await relevancy.ascore(user_input=item["question"], response=result.text)
    p = await precision.ascore(user_input=item["question"], retrieved_contexts=contexts, reference=item["ground_truth"])
    rc = await recall.ascore(user_input=item["question"], retrieved_contexts=contexts, reference=item["ground_truth"])

    return {
        "question": item["question"],
        "blocked": False,
        "answer": result.text,
        "contexts": contexts,
        "ground_truth": item["ground_truth"],
        "faithfulness": f.value,
        "answer_relevancy": r.value,
        "context_precision": p.value,
        "context_recall": rc.value,
    }

async def run_evaluation_async(dataset_path=None):
    items = load_eval_dataset(dataset_path)
    pipeline = RAGPipeline(log_path="logs/evaluation_queries.jsonl")
    llm = build_judge()
    embeddings = build_embeddings()

    rows = []
    for item in items:
        print(f"Valuto: {item['question'][:60]}...")
        rows.append(await score_item(item, pipeline, llm, embeddings))

    keys = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
    scored_rows = [r for r in rows if not r["blocked"]]
    avg = {k: sum(r[k] for r in scored_rows) / len(scored_rows) for k in keys} if scored_rows else {k: None for k in keys}
    blocked_count = len(rows) - len(scored_rows)

    results_dir = _BASE_DIR / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    out_path = results_dir / f"{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"per_question": rows, "average": avg, "blocked_count": blocked_count}, f, indent=2, ensure_ascii=False)

    print(f"\nRisultati salvati in {out_path}")
    if blocked_count:
        print(f"⚠️  {blocked_count}/{len(rows)} domande bloccate dal guardrail Self-RAG (contesto insufficiente)")
    print(json.dumps(avg, indent=2))
    return avg

def run_evaluation(dataset_path=None):
    return asyncio.run(run_evaluation_async(dataset_path))

if __name__ == "__main__":
    run_evaluation()
