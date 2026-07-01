# 💶 RAG Finanziario Locale

**Assistente conversazionale RAG per documenti finanziari, 100% locale: zero costi API, zero dati che lasciano la tua macchina.**

[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Ollama](https://img.shields.io/badge/LLM-Ollama%20(local)-000000)](https://ollama.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Carica un report finanziario, fai domande in linguaggio naturale, ricevi risposte con **citazioni verificabili** sulla fonte esatta — il tutto senza inviare un solo byte a un'API a pagamento. Imbastito attorno a quattro tecniche RAG avanzate (Contextual Retrieval, preservazione delle tabelle, Query Expansion, guardrail Self-RAG anti-allucinazione), non un "chat with your PDF" da tutorial.

![Demo della UI](docs/screenshot.png)

---

## ✨ Cosa lo rende diverso da un RAG "base"

| Tecnica | Perché conta |
|---|---|
| 🧠 **Contextual Retrieval** | Ogni chunk viene contestualizzato con un riassunto dell'intero documento (generato via Ollama) prima dell'embedding, così non perde il contesto generale isolandosi dal resto. |
| 📊 **Preservazione delle tabelle** | Le tabelle Markdown non vengono mai spezzate dal chunking — restano un blocco atomico, intestazione compresa. Cruciale per dati finanziari tabellari. |
| 🔍 **Query Expansion** | La domanda dell'utente viene riformulata in varianti tecniche finanziarie via Ollama prima della ricerca, per recuperare anche quando il vocabolario dell'utente non coincide con quello del documento. |
| 🛡️ **Guardrail Self-RAG** | Prima di generare, un secondo giudizio LLM valuta se il contesto recuperato è davvero sufficiente. Se non lo è, la risposta viene bloccata con un messaggio esplicito — niente "riempitivi" plausibili ma inventati. |
| 🔀 **Hybrid Search + Reranking** | BM25 (corrispondenza lessicale esatta) + ricerca vettoriale, fusi e poi riordinati da un Cross-Encoder sui candidati finali. |
| 📈 **Observability + valutazione quantitativa** | Latenza, token e costo (sempre €0,00) loggati per ogni query; metriche RAGAS (faithfulness, relevancy, precision, recall) calcolate con giudice ed embedding 100% locali. |

---

## 🚀 Quick start

**Prerequisiti:** [Docker Desktop](https://www.docker.com/products/docker-desktop/) e [Ollama](https://ollama.com/download) installati.

```bash
# 1. Avvia Ollama e scarica un modello (una sola volta)
ollama serve
ollama pull llama3

# 2. Clona il repo e avvia tutto il resto con un comando
git clone https://github.com/<tuo-username>/rag-financial-assistant.git
cd rag-financial-assistant
docker compose up -d --build
```

Apri **http://localhost:8501**, carica un report finanziario dalla sidebar (`data/report_finanziario.md` incluso come esempio) e inizia a fare domande.

> 💡 Nessuna API key da configurare: niente OpenAI, niente costi a consumo. L'unica dipendenza esterna è il download iniziale dei modelli (Ollama + sentence-transformers), tutto il resto gira in locale.

**Avvii successivi** (dopo il primo `--build`): doppio click su `start.bat` (Windows) o `./start.sh` (macOS/Linux) — verificano che Ollama sia attivo, alzano i container e aprono il browser in automatico, senza dover digitare nulla.

---

## 🏗️ Architettura

```
Documento ──▶ Ingestion (chunking + contextual retrieval) ──▶ Qdrant (embedding locali, 384-dim)
                                                                       │
Utente ──▶ Query Expansion ──▶ Hybrid Search (BM25 + vettoriale) ──▶ Reranking (Cross-Encoder)
                                                                       │
                                                          Guardrail Self-RAG ──▶ Generazione (Ollama)
                                                                       │
                                                              Risposta + citazioni numerate
```

Diagramma completo e spiegazione di ogni componente nella [relazione tecnica](RELAZIONE_PROGETTO.md).

---

## 📐 Stack tecnologico

| Layer | Scelta |
|---|---|
| LLM | Ollama (llama3 / mistral) — locale |
| Embedding | sentence-transformers, `paraphrase-multilingual-MiniLM-L12-v2` (384-dim, multilingue) |
| Vector DB | Qdrant (containerizzato) |
| Retrieval lessicale | BM25 (`rank-bm25`) |
| Reranking | Cross-Encoder (`ms-marco-MiniLM-L-6-v2`) |
| Frontend | Streamlit, containerizzato |
| Valutazione | RAGAS 0.4 (giudice e embedding 100% locali) |

---

## 📊 Risultati di valutazione

Run end-to-end su un dataset di **28 domande** verificabili contro il report finanziario di esempio (`evaluation/eval_dataset.json`), incluse domande mirate a stressare la lettura di valori presenti solo dentro le tabelle:

| Metrica | Valore | Note |
|---|---|---|
| Faithfulness | **0,77** | Dopo revisione umana di 4 falsi negativi del giudice automatico — vedi sotto. Valore grezzo del giudice: 0,61. |
| Answer Relevancy | 0,89 | |
| Context Precision | 0,83 | |
| Context Recall | **1,00** | Ogni informazione necessaria era sempre tra i chunk recuperati — il retrieval ibrido + reranking non ha mai sofferto di un "buco". |

3 domande su 28 (10,7%) restano bloccate dal guardrail Self-RAG per contesto giudicato insufficiente — comportamento di design, non un bug: il sistema preferisce rifiutarsi piuttosto che rischiare un'allucinazione su un dato finanziario.

**Una scoperta interessante durante la valutazione**: il giudice automatico RAGAS (basato sullo stesso modello locale relativamente piccolo usato dall'app) ha prodotto faithfulness 0,00 su 4 risposte verificabilmente corrette — in un caso addirittura su una citazione testuale letterale della fonte. È stato necessario diagnosticare questo falso negativo, distinguerlo da un vero problema della pipeline, e applicare una correzione tracciabile (mai sovrascrivendo i dati grezzi). Il percorso diagnostico completo — script dedicati, ipotesi testate ed escluse una per una, metodologia di revisione — è documentato nella [relazione tecnica, sezione 8.2](RELAZIONE_PROGETTO.md#82-un-falso-negativo-del-giudice-ragas-diagnosi-e-revisione-umana).

Per rieseguire la valutazione:
```bash
python -m evaluation.evaluate
python inspect_results.py   # ispeziona i risultati per faithfulness crescente
```

Metodologia completa, interpretazione di ogni metrica e l'intero percorso di debug reale (bug di librerie, breaking change di API, problemi di rete locale, disallineamenti terminologici, il falso negativo del giudice) sono documentati nella [relazione tecnica](RELAZIONE_PROGETTO.md).

---

## 📁 Struttura del progetto

```
├── src/                    # pipeline RAG (chunking, retrieval, generazione, config)
├── evaluation/             # valutazione quantitativa RAGAS (28 domande)
├── tests/                  # unit test (chunking) + test di integrazione (pipeline)
├── data/                   # documento finanziario di esempio
├── docs/                   # screenshot per questo README
├── app.py                  # frontend Streamlit con upload e indicizzazione live
├── debug_retrieval.py      # script diagnostico: ispeziona retrieval e guardrail per una query
├── inspect_results.py      # script diagnostico: ordina i risultati di valutazione per faithfulness
├── apply_manual_review.py  # applica e traccia correzioni manuali a falsi negativi del giudice
├── Dockerfile               # immagine dell'app
├── docker-compose.yml        # Qdrant + app, un comando per avviare tutto
├── start.bat / start.sh       # avvio one-click: verifica servizi, alza i container, apre il browser
└── RELAZIONE_PROGETTO.md      # relazione tecnica approfondita
```

---

## 📄 Licenza

[MIT](LICENSE)
