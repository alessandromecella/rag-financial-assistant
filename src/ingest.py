import glob, os, uuid
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from src.config import settings
from src.chunking import chunk_text
from src.ollama_client import chat
 
_SUMMARY_MAX_CHARS = 4000
 
def get_embedder():
    return SentenceTransformer(settings.embedding_model)
 
def get_qdrant():
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
 
def ensure_collection(qdrant):
    names = [c.name for c in qdrant.get_collections().collections]
    if settings.collection_name in names:
        return
    qdrant.create_collection(
        collection_name=settings.collection_name,
        vectors_config=qmodels.VectorParams(size=settings.embedding_dim, distance=qmodels.Distance.COSINE),
    )
 
def reset_collection(qdrant):
    """Cancella e ricrea la collection: utile per svuotare la knowledge base dalla UI."""
    if settings.collection_name in [c.name for c in qdrant.get_collections().collections]:
        qdrant.delete_collection(settings.collection_name)
    ensure_collection(qdrant)
 
def load_documents(data_dir):
    docs = []
    for ext in ("*.md", "*.txt"):
        for path in glob.glob(os.path.join(data_dir, "**", ext), recursive=True):
            with open(path, encoding="utf-8") as f:
                docs.append((os.path.relpath(path, data_dir), f.read()))
    return docs
 
def generate_document_summary(text):
    """Genera un riassunto del documento via Ollama per il Contextual Retrieval."""
    prompt = f"Riassumi in massimo 3 frasi l'argomento e il contesto di questo documento finanziario:\n\n{text[:_SUMMARY_MAX_CHARS]}"
    summary, _ = chat([{"role": "user", "content": prompt}])
    return summary.strip()
 
def ingest_document(filename, content, embedder=None, qdrant=None, batch_size=32):
    """
    Indicizza un singolo documento nella collection Qdrant.
 
    Contextual Retrieval: il riassunto del documento viene concatenato al testo
    di ogni chunk SOLO per calcolare l'embedding (testo contestualizzato).
    Nel payload viene salvato il testo originale del chunk, non quello
    contestualizzato: cosi' le citazioni mostrate all'utente in UI restano
    sempre fedeli alla fonte, senza includere frasi generate dal modello.
    """
    embedder = embedder or get_embedder()
    qdrant = qdrant or get_qdrant()
    ensure_collection(qdrant)
 
    summary = generate_document_summary(content)
    chunks = chunk_text(content, source=filename, chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap)
 
    total = 0
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        # embedding calcolato sul testo contestualizzato (summary + chunk)
        contextual_texts = [f"{summary}\n\n{c.text}" for c in batch]
        embeddings = embedder.encode(contextual_texts).tolist()
        points = [
            qmodels.PointStruct(
                id=str(uuid.uuid4()),
                vector=emb,
                # payload contiene il testo originale del chunk (non quello contestualizzato)
                payload={"text": c.text, "source": c.source, "chunk_id": c.chunk_id, "is_table": c.is_table, "contextual_text": ctx},
            )
            for c, ctx, emb in zip(batch, contextual_texts, embeddings)
        ]
        qdrant.upsert(collection_name=settings.collection_name, points=points)
        total += len(points)
    return total
 
def ingest_directory(data_dir, batch_size=32):
    """Indicizza tutti i file .md e .txt in data_dir (usato da CLI)."""
    embedder = get_embedder()
    qdrant = get_qdrant()
    ensure_collection(qdrant)
 
    documents = load_documents(data_dir)
    if not documents:
        raise ValueError(f"Nessun documento in {data_dir}")
 
    total = 0
    for filename, content in documents:
        n = ingest_document(filename, content, embedder=embedder, qdrant=qdrant, batch_size=batch_size)
        total += n
        print(f"Indicizzato {filename}: {n} chunk")
    return total
 
if __name__ == "__main__":
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else "data"
    n = ingest_directory(data_dir)
    print(f"Fatto: {n} chunk indicizzati.")
 