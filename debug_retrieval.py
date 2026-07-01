"""
Script diagnostico: mostra esattamente quali chunk vengono recuperati
per una query, con punteggio e se sono tabelle, e poi cosa risponde
testualmente il guardrail Self-RAG su quel contesto - per capire se
un fallimento è nel retrieval o nel giudizio del guardrail.

Esecuzione: python debug_retrieval.py "la tua domanda qui"
"""
import sys
from src.retrieval import HybridRetriever
from src.generation import _context_block, is_context_useful

query = sys.argv[1] if len(sys.argv) > 1 else "Qual era il fatturato della regione Nord nel primo trimestre 2025?"
print(f"Query: {query}\n")

r = HybridRetriever()
results = r.retrieve(query)

if not results:
    print("❌ Nessun chunk recuperato.")
else:
    for i, c in enumerate(results, 1):
        tag = "TABELLA" if c.is_table else "testo"
        print(f"[{i}] score={c.score:.4f} | tipo={tag} | fonte={c.source}")
        print(f"    {c.text[:200]}")
        print()

    print("--- Prompt completo (contesto) inviato al guardrail ---")
    print(_context_block(results))
    print()

    print("--- Decisione del guardrail (usa la funzione reale is_context_useful di generation.py) ---")
    decision = is_context_useful(query, results)
    print(f"Contesto giudicato sufficiente: {decision}")

