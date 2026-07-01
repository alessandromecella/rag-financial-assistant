"""
Frontend Streamlit: chat con citazioni espandibili, upload di documenti
finanziari indicizzati al volo, e reset della knowledge base.
Avvio: streamlit run app.py
"""
import streamlit as st
 
from src.pipeline import RAGPipeline
from src.ingest import ingest_document, get_embedder, get_qdrant, reset_collection
 
st.set_page_config(page_title="RAG Finanziario Locale", layout="centered")
st.title("RAG Finanziario — 100% Locale")
st.caption("Carica un report, fai domande, ricevi risposte con fonti citate. Nessuna API a pagamento.")
 
 
@st.cache_resource
def get_pipeline() -> RAGPipeline:
    return RAGPipeline()
 
 
if "messages" not in st.session_state:
    st.session_state.messages = []
 
with st.sidebar:
    st.header("Documento")
    uploaded = st.file_uploader("Carica un report finanziario (.md o .txt)", type=["md", "txt"])
    if uploaded is not None and st.button("Indicizza questo documento", use_container_width=True):
        with st.spinner(f"Indicizzazione di '{uploaded.name}' in corso..."):
            content = uploaded.read().decode("utf-8")
            n_chunks = ingest_document(uploaded.name, content)
            get_pipeline().retriever.invalidate_cache()
        st.success(f"✅ {n_chunks} chunk indicizzati da '{uploaded.name}'. Ora puoi farci domande.")
 
    if st.button("Svuota knowledge base", use_container_width=True):
        reset_collection(get_qdrant())
        get_pipeline().retriever.invalidate_cache()
        st.session_state.messages = []
        st.success("Knowledge base svuotata.")
        st.rerun()
 
    st.divider()
    st.header("Come funziona?")
    st.markdown(
        """
        1. **Contextual retrieval**: riassunto del documento attaccato a ogni chunk
        2. **Hybrid search**: BM25 + ricerca vettoriale (embedding locali)
        3. **Query expansion + reranking** sui candidati
        4. **Guardrail Self-RAG**: blocca la risposta se il contesto è insufficiente
        5. **Generazione locale via Ollama**, citazioni numerate obbligatorie
        """
    )
 
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander(f"📎 {len(message['sources'])} fonti citate"):
                for i, source in enumerate(message["sources"], start=1):
                    st.markdown(f"**[{i}] {source.source}**")
                    st.text(source.text)
                    st.divider()
 
query = st.chat_input("Fai una domanda sul documento caricato...")
 
if query:
    st.session_state.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
 
    with st.chat_message("assistant"):
        with st.spinner("Cerco nel documento..."):
            pipeline = get_pipeline()
            result = pipeline.answer(query)
 
        if result.blocked:
            st.warning(result.text)
        else:
            st.markdown(result.text)
        if result.sources:
            with st.expander(f"📎 {len(result.sources)} fonti citate"):
                for i, source in enumerate(result.sources, start=1):
                    st.markdown(f"**[{i}] {source.source}**")
                    st.text(source.text)
                    st.divider()
 
    st.session_state.messages.append(
        {"role": "assistant", "content": result.text, "sources": result.sources}
    )
 