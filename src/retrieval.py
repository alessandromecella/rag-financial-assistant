from dataclasses import dataclass
from functools import lru_cache
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi
from qdrant_client import QdrantClient
from src.config import settings
from src.ollama_client import chat
 
@dataclass
class RetrievedChunk:
    text: str
    source: str
    chunk_id: int
    score: float
    is_table: bool = False
 
def _normalize(scores):
    """Normalizza una lista di score nell'intervallo [0, 1] (min-max)."""
    if not scores:
        return []
    lo, hi = min(scores), max(scores)
    if hi - lo < 1e-9:
        return [1.0] * len(scores)
    return [(s - lo) / (hi - lo) for s in scores]
 
def _tok(text):
    return text.lower().split()
 
@lru_cache(maxsize=1)
def get_embedder():
    return SentenceTransformer(settings.embedding_model)
 
@lru_cache(maxsize=1)
def get_reranker():
    return CrossEncoder(settings.reranker_model)
 
def get_qdrant():
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None)
 
def expand_query(query):
    """
    Genera varianti tecniche finanziarie della query via Ollama.
    Migliora il recall quando il vocabolario dell'utente non coincide
    con quello del documento (es. 'guadagno' vs 'EBITDA').
    """
    prompt = (f"Genera esattamente {settings.query_expansion_variants} riformulazioni tecniche in ambito "
              f"finanziario della query seguente, una per riga, senza numerazione ne' spiegazioni.\nQuery: {query}")
    text, _ = chat([{"role": "user", "content": prompt}])
    variants = [v.strip("-• ").strip() for v in text.split("\n") if v.strip()]
    return variants[:settings.query_expansion_variants]
 
class HybridRetriever:
    def __init__(self):
        self.qdrant = get_qdrant()
        self._bm25 = None
        self._corpus = []
 
    def invalidate_cache(self):
        """Forza il rebuild dell'indice BM25 al prossimo retrieve (chiamare dopo ogni nuovo ingestion)."""
        self._bm25 = None
        self._corpus = []
 
    def build_bm25_index(self):
        """
        Costruisce l'indice BM25 in memoria scorrendo l'intera collection Qdrant.
        Scelta di design consapevole: per dataset di documentazione (migliaia di chunk)
        e' accettabile; per dataset enterprise (>100k chunk) andrebbe sostituito
        con un indice persistente (es. Elasticsearch).
        """
        points, offset = [], None
        while True:
            batch, offset = self.qdrant.scroll(collection_name=settings.collection_name, limit=256, offset=offset)
            points.extend(batch)
            if offset is None:
                break
        self._corpus = [
            RetrievedChunk(p.payload["text"], p.payload["source"], p.payload["chunk_id"], 0.0, p.payload.get("is_table", False))
            for p in points
        ]
        self._bm25 = BM25Okapi([_tok(c.text) for c in self._corpus])
 
    def _bm25_search(self, query, top_k):
        if self._bm25 is None:
            self.build_bm25_index()
        scores = self._bm25.get_scores(_tok(query))
        ranked = sorted(zip(self._corpus, scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [RetrievedChunk(c.text, c.source, c.chunk_id, s, c.is_table) for c, s in ranked]
 
    def _vector_search(self, query, top_k):
        emb = get_embedder().encode(query).tolist()
        hits = self.qdrant.query_points(collection_name=settings.collection_name, query=emb, limit=top_k).points
        return [
            RetrievedChunk(h.payload["text"], h.payload["source"], h.payload["chunk_id"], h.score, h.payload.get("is_table", False))
            for h in hits
        ]
 
    def hybrid_search(self, query):
        """
        Ricerca ibrida su tutte le varianti della query (originale + espanse).
 
        Per ogni variante recupera candidati da BM25 (lessicale, bravo su termini
        esatti) e da Qdrant vettoriale (semantico, bravo su sinonimi e concetti).
        Gli score delle due liste vengono normalizzati separatamente e fusi con
        peso hybrid_alpha (0=solo BM25, 1=solo vettoriale, default 0.5).
        Un chunk recuperato da piu' varianti accumula score piu' alto, fungendo
        da segnale di rilevanza piu' robusto.
        """
        queries = [query] + expand_query(query)
        fused = {}
        for q in queries:
            v_hits = self._vector_search(q, settings.vector_top_k)
            b_hits = self._bm25_search(q, settings.bm25_top_k)
            v_norm = _normalize([h.score for h in v_hits])
            b_norm = _normalize([h.score for h in b_hits])
            for h, s in zip(v_hits, v_norm):
                key = (h.source, h.chunk_id)
                contrib = settings.hybrid_alpha * s
                if key in fused:
                    fused[key].score += contrib
                else:
                    fused[key] = RetrievedChunk(h.text, h.source, h.chunk_id, contrib, h.is_table)
            for h, s in zip(b_hits, b_norm):
                key = (h.source, h.chunk_id)
                contrib = (1 - settings.hybrid_alpha) * s
                if key in fused:
                    fused[key].score += contrib
                else:
                    fused[key] = RetrievedChunk(h.text, h.source, h.chunk_id, contrib, h.is_table)
        return sorted(fused.values(), key=lambda c: c.score, reverse=True)
 
    def retrieve(self, query):
        """
        Pipeline completa: hybrid search -> reranking con Cross-Encoder.
        Il Cross-Encoder valuta query e chunk insieme (non separatamente come
        gli embedding), producendo uno score di rilevanza piu' preciso ma piu'
        costoso: per questo viene applicato solo sui top candidati pre-filtrati,
        non sull'intera collection.
        """
        candidates = self.hybrid_search(query)
        if not candidates:
            return []
        reranker = get_reranker()
        pairs = [[query, c.text] for c in candidates]
        scores = reranker.predict(pairs)
        ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)[:settings.rerank_top_k]
        return [RetrievedChunk(c.text, c.source, c.chunk_id, float(s), c.is_table) for c, s in ranked]
 