"""
Test di integrazione della pipeline RAG: chunking -> retriever -> generator.

A differenza di tests/test_chunking.py, questi test richiedono i servizi
vivi (Qdrant + Ollama) e almeno un documento già indicizzato:
    docker compose up -d
    ollama serve
    python -m src.ingest data

Esecuzione: pytest tests/test_pipeline.py -v
Oppure come script standalone: python tests/test_pipeline.py
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import pytest
from src.chunking import chunk_text
from src.retrieval import HybridRetriever
from src.generation import generate_answer
from src.pipeline import RAGPipeline

SAMPLE_TEXT = (
    "Il fatturato è cresciuto del 12%. Ecco il dettaglio per regione.\n\n"
    "| Regione | Fatturato |\n|---------|-----------|\n| Nord | 1.8M |\n\n"
    "Il management si aspetta un trend simile anche nel Q2."
)


def test_chunking_produces_valid_chunks():
    """Il 'parser': verifica che il chunking produca chunk non vuoti e preservi la tabella."""
    chunks = chunk_text(SAMPLE_TEXT, source="test.md", chunk_size=200, chunk_overlap=30)
    assert len(chunks) > 0
    assert all(c.text.strip() for c in chunks)
    assert any(c.is_table for c in chunks), "la tabella deve restare un chunk atomico"


@pytest.fixture(scope="module")
def retriever():
    r = HybridRetriever()
    try:
        r.build_bm25_index()
    except Exception as e:
        pytest.skip(f"Qdrant non raggiungibile: {e}")
    if not r._corpus:
        pytest.skip("Nessun documento indicizzato: esegui 'python -m src.ingest data' prima di questo test")
    return r


def test_retriever_returns_chunks(retriever):
    """Il retriever: verifica che restituisca oggetti RetrievedChunk validi."""
    results = retriever.retrieve("Qual è il fatturato dell'azienda?")
    assert isinstance(results, list)
    assert len(results) > 0
    assert all(hasattr(c, "text") and hasattr(c, "source") and hasattr(c, "score") for c in results)


def test_generator_produces_valid_answer(retriever):
    """Il generator: verifica che produca una risposta valida dati i chunk del retriever."""
    query = "Qual è l'EBITDA del trimestre?"
    chunks = retriever.retrieve(query)
    answer = generate_answer(query, chunks)
    assert isinstance(answer.text, str) and len(answer.text) > 0
    assert isinstance(answer.blocked, bool)
    if not answer.blocked:
        assert len(answer.sources) > 0


def test_full_pipeline_end_to_end(retriever):
    """Comunicazione end-to-end: chunking (offline) + retriever + generator orchestrati da RAGPipeline."""
    pipeline = RAGPipeline(log_path="logs/test_pipeline.jsonl")
    result = pipeline.answer("Qual è stato il fatturato consolidato del Q1 2026?")
    assert isinstance(result.text, str) and len(result.text) > 0
    if not result.blocked:
        assert all(hasattr(s, "text") for s in result.sources)


if __name__ == "__main__":
    test_chunking_produces_valid_chunks()
    print("✅ Parser/chunking: OK")

    try:
        r = HybridRetriever()
        r.build_bm25_index()
    except Exception as e:
        print(f"⚠️  Qdrant non raggiungibile, salto retriever/generator/pipeline: {e}")
        sys.exit(0)

    if not r._corpus:
        print("⚠️  Nessun documento indicizzato (esegui 'python -m src.ingest data'), salto il resto")
        sys.exit(0)

    test_retriever_returns_chunks(r)
    print("✅ Retriever: OK")
    test_generator_produces_valid_answer(r)
    print("✅ Generator: OK")
    test_full_pipeline_end_to_end(r)
    print("✅ Pipeline end-to-end: OK")
