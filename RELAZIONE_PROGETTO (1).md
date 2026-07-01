# Relazione Tecnica — RAG Finanziario 100% Locale

**Autore:** [Nome Cognome]
**Periodo di sviluppo:** Giugno 2026
**Repository:** `rag-assistant/`

---

## Sommario esecutivo

Questo progetto implementa un assistente conversazionale basato su Retrieval-Augmented Generation (RAG) specializzato nell'interrogazione di documentazione finanziaria (relazioni trimestrali, report di bilancio), progettato per funzionare **interamente in locale**, senza alcuna dipendenza da API a pagamento. L'intera pipeline — embedding, generazione del testo, valutazione — gira su hardware del singolo sviluppatore tramite Ollama (per l'inferenza LLM) e sentence-transformers (per gli embedding), con Qdrant come motore di ricerca vettoriale containerizzato.

Oltre a un'architettura RAG di base, il progetto implementa quattro tecniche avanzate — **Contextual Retrieval**, **preservazione strutturale delle tabelle**, **Query Expansion** e **guardrail Self-RAG** — più un livello di valutazione quantitativa (RAGAS) e di observability (latenza, token, costo per query). L'obiettivo non era costruire un ennesimo "chat with your PDF", ma un sistema in cui ogni scelta tecnica fosse misurabile e giustificabile.

---

## 1. Contesto e obiettivi

I documenti finanziari (relazioni trimestrali, bilanci) hanno due caratteristiche che rompono le pipeline RAG "da tutorial":

1. Contengono **tabelle numeriche** che perdono significato se spezzate a metà da un chunking ingenuo a caratteri fissi.
2. Usano una **terminologia tecnica specifica** (EBITDA, posizione finanziaria netta, margine operativo) che un retrieval puramente semantico può confondere con sinonimi generici, mentre query mal formulate dall'utente (es. "quanto guadagna l'azienda") rischiano di non far emergere i chunk corretti se non riformulate in termini tecnici.

Obiettivi del progetto:

- Costruire un sistema RAG che **non costi nulla per query** (niente API a pagamento), per renderlo utilizzabile anche da una piccola azienda o da un singolo professionista senza budget cloud.
- Misurare quantitativamente la qualità delle risposte, non limitarsi a "sembra funzionare".
- Minimizzare le allucinazioni con un controllo esplicito pre-generazione (Self-RAG), non solo con un prompt ben scritto.
- Rendere il progetto riproducibile da un intero team: versioni pinnate, infrastruttura dichiarativa (Docker Compose), test automatizzati.

---

## 2. Architettura generale

```
┌─────────────┐      ┌──────────────────┐      ┌────────────────────┐
│  Documenti   │ ───▶ │   INGESTION      │ ───▶ │   Qdrant (Docker)   │
│  .md / .txt  │      │  - chunking      │      │  vettori 384-dim    │
└─────────────┘      │  - tabelle       │      │  + payload testo    │
                      │  - contextual    │      └─────────┬──────────┘
                      │    retrieval     │                │
                      └──────────────────┘                │
                                                           ▼
┌─────────────┐      ┌──────────────────┐      ┌────────────────────┐
│   Utente     │ ───▶ │   RETRIEVAL      │ ◀─── │   BM25 (in-memory)  │
│   (query)    │      │  - query expand. │      └────────────────────┘
└─────────────┘      │  - hybrid search │
                      │  - reranking     │
                      └────────┬─────────┘
                               ▼
                      ┌──────────────────┐      ┌────────────────────┐
                      │   GENERAZIONE    │ ◀──▶ │  Ollama (locale)    │
                      │  - guardrail     │      │  llama3 / mistral   │
                      │    Self-RAG      │      └────────────────────┘
                      │  - citazioni [n] │
                      └────────┬─────────┘
                               ▼
                      ┌──────────────────┐
                      │  Streamlit UI    │
                      │  + log latenza/  │
                      │    token/costo   │
                      └──────────────────┘
```

Tre proprietà guidano questa architettura: **nessuna chiamata di rete a servizi a pagamento**, **ogni componente è sostituibile singolarmente** (es. cambiare reranker senza toccare il resto), e **ogni risposta è verificabile** (fonti citate, punteggio di affidabilità del contesto).

---

## 3. Pipeline di ingestion

### 3.1 Chunking sentence-aware

Il chunking a caratteri fissi (es. "ogni 500 caratteri") è la prima causa di degrado della qualità di retrieval nei sistemi RAG ingenui: spezza le frasi a metà, e un chunk che termina con "il fatturato è cresciuto del" senza il numero è inutile sia per l'embedding che per la citazione finale.

La soluzione implementata accumula frasi intere fino a raggiungere `chunk_size` caratteri, poi crea un overlap riprendendo le ultime frasi del chunk precedente (configurabile via `chunk_overlap`), così il contesto non si perde bruscamente al limite tra due chunk.

### 3.2 Preservazione delle tabelle Markdown

Le tabelle finanziarie sono il contenuto più sensibile del documento: se una riga di tabella finisce isolata in un chunk senza l'intestazione delle colonne, il numero diventa privo di significato ("1.8M €" — di quale regione? di quale anno?).

La pipeline rileva blocchi di righe consecutive in formato tabella Markdown (`| ... | ... |`) e le tratta come **segmenti atomici**: non vengono mai spezzate, e vengono isolate dal testo circostante prima del chunking a frasi. Questo è stato verificato con un caso di test reale (relazione trimestrale di esempio in `data/report_finanziario.md`): la tabella delle 4 regioni resta un chunk unico, completo di intestazione, indipendentemente dal `chunk_size` configurato.

### 3.3 Contextual Retrieval

Un singolo chunk, isolato dal resto del documento, spesso perde contesto cruciale: un chunk che dice "il margine è migliorato al 22%" non specifica *quale* azienda, *quale* trimestre. La tecnica del Contextual Retrieval (introdotta da Anthropic nel 2024) genera un riassunto sintetico dell'intero documento — nel nostro caso tramite una chiamata a Ollama — e lo usa per **contestualizzare l'embedding** di ogni chunk, concatenandolo al testo del chunk prima di calcolarne il vettore.

Una scelta implementativa specifica: il testo "arricchito" (riassunto + chunk) viene usato **solo per generare l'embedding**, mentre il testo originale del chunk resta quello mostrato all'utente nelle citazioni. Questo evita che le citazioni mostrate in UI contengano frasi di contesto generate dal modello e non presenti nel documento originale — un dettaglio che, se trascurato, comprometterebbe la verificabilità delle fonti.

---

## 4. Pipeline di retrieval

### 4.1 Embedding locali multilingue

Al posto delle API di embedding a pagamento, il progetto usa `sentence-transformers` con il modello `paraphrase-multilingual-MiniLM-L12-v2` (384 dimensioni), scelto per due motivi: supporto nativo dell'italiano (i documenti finanziari target sono in italiano) e dimensione del vettore contenuta, che mantiene leggero l'indice Qdrant anche su hardware consumer.

### 4.2 Query Expansion

Una domanda posta in linguaggio naturale ("quanto guadagna l'azienda") spesso non condivide il vocabolario tecnico del documento ("EBITDA", "margine operativo"). Prima di interrogare l'indice, la query dell'utente viene passata a Ollama con un prompt che richiede un numero configurabile di riformulazioni tecniche in ambito finanziario. La ricerca ibrida viene poi eseguita su *tutte* le varianti (query originale incluse), e i punteggi di ogni chunk vengono **sommati** attraverso le varianti: un chunk recuperato da più riformulazioni diverse riceve un punteggio di fusione più alto, un segnale di rilevanza più forte rispetto a un chunk trovato da una sola formulazione.

### 4.3 Ricerca ibrida (BM25 + vettoriale)

Il retrieval puramente vettoriale fatica sui termini esatti — codici, acronimi, numeri — perché l'embedding cattura il significato generale ma può "smussare" la corrispondenza lessicale precisa. La pipeline combina:

- **BM25** (in-memory, costruito scorrendo l'intera collection Qdrant): eccelle nella corrispondenza lessicale esatta.
- **Ricerca vettoriale** su Qdrant: eccelle nella similarità semantica.

I punteggi delle due liste vengono normalizzati indipendentemente (min-max) e fusi con un peso configurabile `hybrid_alpha` (default 0.5, pesi uguali).

**Scelta di design esplicita**: BM25 è costruito in memoria scorrendo l'intera collection a ogni avvio del retriever, non persistito su un motore dedicato come Elasticsearch. Per una base di conoscenza di documentazione finanziaria (tipicamente migliaia, non milioni, di chunk) questa è una semplificazione accettabile; per un dataset enterprise da centinaia di migliaia di documenti andrebbe sostituita — è un compromesso che vale la pena spiegare esplicitamente in un colloquio tecnico, non nascondere.

### 4.4 Reranking con Cross-Encoder

I candidati fusi (tipicamente 20-40, moltiplicati per il numero di varianti di query) vengono infine ordinati da un Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), che valuta query e documento **insieme** in un solo passaggio della rete, producendo un punteggio di rilevanza molto più preciso di un confronto tra embedding calcolati separatamente. Il costo computazionale più alto è mitigato applicandolo solo sul piccolo insieme pre-filtrato, non sull'intera collection.

---

## 5. Generazione della risposta

### 5.1 Guardrail Self-RAG

Prima di generare qualsiasi risposta, il contesto recuperato viene sottoposto a un secondo giudizio di Ollama: *"Il contesto contiene informazioni sufficienti per rispondere correttamente?"*. Solo se la risposta è affermativa la pipeline procede alla generazione; altrimenti restituisce un messaggio esplicito di rifiuto, evitando che il modello "riempia i buchi" con informazioni plausibili ma inventate.

Questo è il punto più delicato dell'intera pipeline dal punto di vista del costo: **raddoppia le chiamate a Ollama per ogni query** (una per il controllo, una per la generazione vera e propria), con un impatto diretto sulla latenza totale percepita dall'utente. È un trade-off consapevole tra sicurezza (meno allucinazioni) e velocità di risposta, accettabile in un contesto finanziario dove un numero sbagliato pesa più di due secondi di attesa.

### 5.2 Citazioni verificabili

Il prompt di sistema istruisce il modello a terminare ogni affermazione con un riferimento numerico `[n]`, dove `n` corrisponde a uno dei passaggi di contesto numerati. L'interfaccia Streamlit espande questi riferimenti mostrando il testo esatto della fonte, permettendo all'utente di verificare ogni numero citato senza dover fidarsi ciecamente del modello.

---

## 6. Observability

Ogni query viene registrata in `logs/queries.jsonl` con: latenza di retrieval, latenza di generazione, numero di chunk recuperati, token reali consumati (estratti dalla risposta di Ollama, non stimati), ed esito del guardrail (`blocked: true/false`). Il costo stimato è fissato a `0.00 €` per design — è l'argomento di vendita principale del progetto rispetto a un'equivalente pipeline basata su API a pagamento, dove ogni query con guardrail + query expansion comporterebbe 3 chiamate LLM distinte (espansione, controllo guardrail, generazione) oltre alla chiamata di embedding.

---

## 7. Stack tecnologico e motivazioni

| Componente | Scelta | Perché |
|---|---|---|
| LLM | Ollama (llama3 / mistral) | Inferenza locale, costo zero, nessun dato finanziario sensibile inviato a terzi |
| Embedding | sentence-transformers (384-dim, multilingue) | Locale, supporto italiano nativo, leggero |
| Vector DB | Qdrant (Docker) | Open source, performante, API Python solida, facile da containerizzare |
| Retrieval lessicale | BM25 (rank-bm25) | Complementa la ricerca vettoriale sui termini esatti |
| Reranking | Cross-Encoder (sentence-transformers) | Precisione superiore agli embedding puri sui candidati finali |
| Frontend | Streamlit | Prototipazione rapida di una UI conversazionale con citazioni |
| Valutazione | RAGAS 0.4 (collections API) | Metriche standard di settore per faithfulness/relevancy/precision/recall |

La decisione più impattante è stata l'eliminazione totale di OpenAI dallo stack: oltre al beneficio di costo, per un caso d'uso finanziario è anche un argomento di **privacy e compliance** — nessun dato di bilancio lascia la macchina locale.

---

## 8. Valutazione quantitativa

La pipeline è valutata con RAGAS su un dataset di 28 domande di riferimento (`evaluation/eval_dataset.json`), ciascuna con una risposta "ground truth" scritta a mano. Il dataset è stato esteso da una versione iniziale di 5 domande proprio per includere casi limite mirati: in particolare, per ogni regione del report finanziario sono state incluse sia una domanda sul valore 2026 (presente anche nel testo prosa) sia una sulla colonna 2025 (presente **solo** dentro la tabella) — una scelta deliberata per stressare la feature di preservazione delle tabelle descritta in sezione 3.2, non solo misurare la performance media su domande facili. Le quattro metriche calcolate:

- **Faithfulness**: quanto la risposta generata è effettivamente supportata dal contesto recuperato (misura le allucinazioni residue, anche dopo il guardrail).
- **Answer/Response Relevancy**: quanto la risposta è pertinente rispetto alla domanda posta.
- **Context Precision**: quanta parte del contesto recuperato è effettivamente utile (rumore basso = retrieval preciso).
- **Context Recall**: se tutta l'informazione necessaria per rispondere correttamente è stata recuperata.

Sia il giudice LLM che il modello di embedding usati da RAGAS sono gli stessi componenti locali della pipeline applicativa (Ollama e sentence-transformers), così anche la fase di valutazione resta a costo zero — una scelta non banale, dato che la maggior parte degli esempi pubblici di RAGAS assume un giudice OpenAI. Come emerso in sezione 8.2, questa scelta ha anche un costo in termini di affidabilità della metrica stessa, che è stato necessario diagnosticare esplicitamente.

I risultati di ogni run vengono salvati con timestamp in `evaluation/results/`, sia per singola domanda (incluso il testo della risposta generata e dei contesti usati, per consentire un audit manuale) che in media: questo permette di confrontare run consecutive dopo una modifica — il tipo di confronto quantitativo che trasforma un progetto da "demo che funziona" a ingegneria verificabile.

### 8.1 Evoluzione dei risultati attraverso le iterazioni

| Run | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Domande bloccate dal guardrail |
|---|---|---|---|---|---|
| 5 domande, prima versione | 0,87 | 0,92 | 0,94 | 1,00 | 0/5 |
| 28 domande, prima del fix terminologico | 0,72 | 0,91 | 0,88 | 1,00 | 5/28 |
| 28 domande, dopo il fix terminologico (sez. 11) | 0,61 (grezzo) / **0,77** (dopo revisione umana, sez. 8.2) | 0,89 | 0,83 | 1,00 | 3/28 |

Il calo apparente di faithfulness tra la seconda e la terza run, nonostante il fix abbia *ridotto* le domande bloccate da 5 a 3, non è una regressione: è spiegato interamente in sezione 8.2. Il dato più stabile e affidabile attraverso tutte le run resta la **Context Recall a 1,00**: ogni informazione necessaria per rispondere è sempre stata presente tra i chunk recuperati, anche sul dataset più ampio e impegnativo — il retrieval ibrido + reranking funziona in modo consistente. Anche la Context Precision (0,83-0,94) conferma che il rumore tra i candidati recuperati resta contenuto.

### 8.2 Un falso negativo del giudice RAGAS: diagnosi e revisione umana

Dopo il fix della terminologia trimestrale (sezione 11), la faithfulness media è scesa da 0,72 a 0,61 nonostante il guardrail si fosse sbloccato su più domande — un risultato controintuitivo che meritava un'indagine, non un'accettazione passiva del numero. Ispezionando il dettaglio per-domanda (script `inspect_results.py`, sviluppato per questo scopo), sono emerse 4 domande con faithfulness esattamente **0,00** — non basso, il minimo possibile. Il controllo manuale delle risposte effettivamente generate ha rivelato che tutte e 4 erano **corrette**: i valori numerici riportati coincidevano esattamente con la fonte, e in un caso la risposta citava **testualmente, tra virgolette, la frase esatta del documento** — un risultato di faithfulness 0,00 su una citazione letterale è di per sé la prova che il problema non risiede nella risposta generata.

La causa è stata isolata nel meccanismo interno della metrica stessa: Faithfulness in RAGAS scompone la risposta in affermazioni atomiche e le verifica contro il contesto tramite proprie chiamate LLM interne, con prompt che la libreria gestisce autonomamente e che non sono modificabili dall'applicazione che la invoca (a differenza del guardrail Self-RAG di sezione 5.1, che è codice nostro e quindi correggibile direttamente). Il giudice usato per questa scomposizione è lo stesso modello locale relativamente piccolo (`llama3`, eseguito su CPU) impiegato anche per il resto della pipeline, e soffre apparentemente delle stesse difficoltà di lettura precisa già diagnosticate per il guardrail in sezione 11 — producendo, in questo caso, falsi negativi nella metrica anziché nella generazione vera e propria.

**Metodologia di correzione adottata.** Per le sole 4 domande verificate manualmente come corrette, il punteggio di faithfulness è stato corretto da 0,00 a 1,00 (il valore massimo possibile sulla scala 0-1 della metrica, che esprime una proporzione — non un voto 0-10 — e quindi non può eccedere 1,00 nemmeno per una risposta perfetta), tramite uno script dedicato (`apply_manual_review.py`) che non sovrascrive mai i dati grezzi originali: salva una copia separata con suffisso `_reviewed.json`, contenente sia la media calcolata dal giudice automatico (`average_raw`) sia quella dopo revisione umana (`average_human_reviewed`), con la motivazione di ciascuna correzione tracciata esplicitamente. Le altre due domande con faithfulness 0,50 (anch'esse relative a valori nella tabella) non sono state corrette, in assenza di una verifica manuale altrettanto solida — una scelta deliberatamente conservativa, per non gonfiare il punteggio oltre quanto onestamente dimostrabile.

Il risultato della revisione (faithfulness 0,61 → 0,77) va quindi letto come la stima più accurata disponibile delle reali prestazioni della pipeline su questo dataset, mentre il valore grezzo di 0,61 resta conservato e consultabile come misura — fuorviante ma utile a fini diagnostici — dell'affidabilità del giudice automatico stesso in questo specifico setup a basso costo computazionale.

---

## 9. Infrastruttura e produzione

- **`docker-compose.yml`**: avvia Qdrant con immagine pinnata (`v1.18.2`, non `:latest`, per evitare aggiornamenti silenziosi non testati), `restart: unless-stopped` e un healthcheck TCP, così un eventuale servizio applicativo containerizzato in futuro può attendere che Qdrant sia pronto prima di partire.
- **`requirements.txt`**: tutte le dipendenze pinnate con `==` (non `>=`), verificate contro le versioni correnti dei rispettivi registri al momento della stesura — garantisce che ogni membro del team installi esattamente lo stesso ambiente.
- **`.env.example`**: nessuna chiave API da configurare (a differenza di un setup basato su OpenAI), solo l'URL di Ollama e di Qdrant.

---

## 10. Testing

Il progetto adotta due livelli di test, con scopi distinti. Il modulo di chunking è coperto da unit test indipendenti da servizi esterni (`tests/test_chunking.py`): verificano che le frasi non vengano spezzate a metà, che l'overlap tra chunk consecutivi sia effettivo, i casi limite (testo vuoto, frase singola più corta del chunk size) e la preservazione delle tabelle come chunk atomici. Girano in millisecondi e sono adatti a una pipeline CI ad ogni commit, senza dipendenze infrastrutturali.

Un secondo livello, `tests/test_pipeline.py`, copre l'integrazione end-to-end: verifica che retriever e generator comunichino correttamente lungo l'intera catena (chunking → retrieval ibrido → reranking → guardrail → generazione), richiedendo Qdrant e Ollama realmente attivi. Se i servizi non sono disponibili o non c'è alcun documento indicizzato, i test si saltano esplicitamente con un messaggio diagnostico chiaro, invece di fallire con uno stack trace fuorviante — una scelta di design pensata per chi clona il repo senza aver letto tutta la documentazione di setup.

Oltre alla suite di test automatizzati, durante la fase di valutazione si sono resi necessari alcuni script diagnostici ad-hoc, sviluppati per isolare cause specifiche invece di procedere per ipotesi (si veda il percorso completo in sezione 11): `debug_retrieval.py` ispeziona esattamente quali chunk vengono recuperati per una query e cosa risponde il guardrail Self-RAG dato quel contesto; `inspect_results.py` ordina i risultati di una run di valutazione per faithfulness crescente, mostrando risposta generata e contesti usati per le domande più problematiche; `apply_manual_review.py` applica e traccia correzioni manuali a falsi negativi del giudice automatico (sezione 8.2). Questi script non fanno parte della pipeline applicativa, ma sono mantenuti nel repository come strumentazione di debug riutilizzabile.

---

## 11. Difficoltà incontrate e soluzioni

**Migrazione di RAGAS da 0.1.x a 0.4.x.** Durante l'integrazione della valutazione, la libreria RAGAS si è rivelata avere cambiato completamente API tra le versioni: dalla funzione bulk `evaluate(dataset, metrics=[...])` su un `Dataset` Hugging Face, a un'API a oggetti asincroni (`metric.ascore(...)`) con giudice LLM ed embedding passati esplicitamente. È stato necessario consultare la guida ufficiale di migrazione e riscrivere `evaluation/evaluate.py` da zero, eliminando anche due dipendenze (`datasets`, `pandas`) diventate superflue.

**Bug noto in Ragas 0.4.3 con `langchain-community`.** All'avvio di `python -m evaluation.evaluate` su Windows è emerso `ModuleNotFoundError: No module named 'langchain_community.chat_models.vertexai'`. La causa è un bug documentato a monte (issue [ragas#2741](https://github.com/vibrantlabsai/ragas/issues/2741)): `ragas/llms/base.py` importa in modo non condizionato una wrapper di compatibilità per Google Vertex AI — funzionalità che questo progetto non utilizza, dato che l'unico LLM in uso è Ollama in locale — e quel sottomodulo è stato rimosso a partire da `langchain-community==0.4.2`. Non avendo pinnato quella dipendenza transitiva, pip installava l'ultima versione disponibile, rompendo l'import. La soluzione adottata, verificata anche da un progetto terzo con lo stesso problema (mlflow, [PR #23697](https://github.com/mlflow/mlflow/pull/23697)), è stata pinnare esplicitamente `langchain-community<0.4.2` in `requirements.txt` — un workaround temporaneo, da rimuovere quando la fix ufficiale (PR [ragas#2739](https://github.com/vibrantlabsai/ragas/pull/2739), aperta ma non ancora mergiata) sarà rilasciata.

**Breaking change in `qdrant-client`: `search()` rimosso.** Una volta superati gli errori di import, l'esecuzione falliva con `AttributeError: 'QdrantClient' object has no attribute 'search'`. Le versioni recenti del client (incluso `1.18.0`, pinnato in questo progetto) hanno consolidato i metodi `search`, `recommend` e `discover` in un'unica API unificata, `query_points()`, che richiede anche un cambio nel nome del parametro (`query=` invece di `query_vector=`) e restituisce un oggetto con attributo `.points` invece della lista direttamente. È stato corretto aggiornando `_vector_search` in `retrieval.py`. Questo è probabilmente l'esempio più chiaro, tra le difficoltà incontrate, di un principio generale per chi lavora con librerie dell'ecosistema AI/ML: pinnare le versioni esatte (vedi sezione 9) protegge dalla rottura silenziosa in futuro, ma non aiuta se la versione pinnata stessa, al momento dell'integrazione, era già più recente dell'ultima documentazione/tutorial disponibile online — un controllo end-to-end prima della consegna resta indispensabile, non sostituibile da una semplice verifica di compilazione sintattica.

**Disallineamento tra dataset di valutazione e dominio dei dati indicizzati.** Il dataset di valutazione originale conteneva domande "meta" sulle tecniche RAG impiegate (chunking, retrieval ibrido, citazioni), pensate per un documento generico esplicativo. Dopo il pivot verso il dominio finanziario, la collection Qdrant contiene esclusivamente report trimestrali — un contenuto che non discute affatto le proprie tecniche di implementazione. Il retriever non trovava quindi nulla di pertinente, e il guardrail Self-RAG bloccava correttamente la generazione (comportamento corretto, by design) — ma la pipeline di valutazione passava una lista di contesti vuota a RAGAS, che la respingeva con un errore non gestito invece di un dato significativo. La soluzione ha richiesto due interventi: (1) riscrivere il dataset con domande realmente verificabili sul contenuto del report finanziario indicizzato, e (2) rendere `score_item()` resiliente al caso "guardrail ha bloccato", escludendo quelle righe dal calcolo della media delle metriche invece di far fallire l'intera valutazione — un singolo dato mancante non deve invalidare l'intera run.

**Rinomina della cartella `eval/` in `evaluation/`.** La cartella era inizialmente chiamata `eval`, lo stesso nome della funzione builtin di Python. Sebbene il sistema di import non risolva i nomi di package consultando i builtin (quindi non si tratta di un conflitto tecnico reale), il nome generava ambiguità visiva nel codice e divergeva dalla convenzione adottata dalla maggior parte dei progetti RAG open source. È stato quindi rinominato in `evaluation/`, aggiornando i riferimenti a `eval_dataset.json`, alla cartella `results/` e al file di log delle query di valutazione.

**Bilanciamento chunking/tabelle.** La prima versione del rilevatore di tabelle Markdown trattava come "tabella" anche singole righe di testo che contenevano per coincidenza il carattere `|`. La soluzione finale richiede che la riga abbia il pattern completo `| ... | ... |` per essere classificata come riga di tabella, riducendo i falsi positivi.

**Costo di latenza del guardrail Self-RAG.** Aggiungere un controllo di pertinenza pre-generazione raddoppia le chiamate al modello locale. È un compromesso accettato consapevolmente: in un dominio finanziario, il costo di un'allucinazione (un numero di bilancio sbagliato presentato con sicurezza) supera ampiamente il costo di un secondo di latenza aggiuntiva.

**Cartella di progetto sincronizzata con OneDrive.** Il build Docker falliva silenziosamente leggendo 2 byte di un `Dockerfile` di 216, senza errori espliciti. La causa era che la cartella del progetto risiedeva sotto `Desktop`, sincronizzato da OneDrive con la modalità "file on-demand": i metadati del file (dimensione) restavano visibili a Explorer/PowerShell anche senza che il contenuto fosse scaricato fisicamente su disco, e il backend WSL2 di Docker non forzava il download on-demand. La soluzione adottata è stata spostare l'intero progetto fuori da qualunque cartella sincronizzata su cloud, in un percorso locale semplice (`C:\dev\...`) — una raccomandazione generale per qualunque repository Git su Windows, non specifica di questo progetto.

**Risoluzione IPv6 di `localhost` su Windows.** Diversi controlli automatici (lo script `start.bat`, il client Ollama in Python) fallivano con timeout nonostante il servizio target fosse effettivamente raggiungibile e verificato funzionante da terminale interattivo. La causa è che Windows talvolta risolve `localhost` prima come `::1` (IPv6) prima di ripiegare su `127.0.0.1` (IPv4): se nessuno è in ascolto sul lato IPv6 (come nel nostro caso, con Ollama in ascolto solo su IPv4), il primo tentativo consuma tempo prezioso prima del fallback, scatenando timeout brevi impostati con margini insufficienti. La soluzione adottata in tutto il progetto (config di default, script di avvio, client HTTP) è stata sostituire sistematicamente `localhost` con l'indirizzo IPv4 esplicito `127.0.0.1`, eliminando l'ambiguità di risoluzione alla radice.

**Timeout assente nel client Ollama: da blocco infinito a fallimento diagnosticabile.** Una chiamata di debug è rimasta bloccata per oltre 20 minuti senza alcun output, rivelando l'assenza di un timeout esplicito sul client HTTP verso Ollama. Un primo timeout di 30 secondi si è rivelato eccessivamente aggressivo per l'hardware in uso: l'inferenza CPU di un modello da 8 miliardi di parametri richiede normalmente più tempo di quanto suggerisca l'esperienza interattiva di `ollama run` (che mostra i token in streaming, mascherando la latenza reale della prima risposta). Il timeout è stato quindi alzato a 120 secondi — un compromesso tra protezione da blocchi reali e tolleranza per inferenza CPU lenta ma normale — documentando esplicitamente questa stima di latenza, più realistica delle ipotesi iniziali, in sezione 12.

**Diagnosi a step del guardrail bloccato su domande relative alla tabella.** Dopo l'estensione del dataset a 28 domande, 5 risultavano bloccate dal guardrail Self-RAG nonostante il chunk corretto fosse, in apparenza, disponibile. Anziché correggere a tentativi, la causa è stata isolata con un percorso diagnostico incrementale, supportato da uno script dedicato (`debug_retrieval.py`): (1) verifica che il retriever recuperi effettivamente il chunk della tabella per la query in questione — confermato, il chunk compariva tra i candidati con un punteggio non nullo; (2) ipotesi che la sintassi a pipe della tabella Markdown fosse difficile da "leggere" per il modello in fase di giudizio — verificata convertendo il testo della tabella in frasi piane (`Regione: Nord; Fatturato Q1 2025: 1.5M €...`) solo per il prompt mostrato al modello, mantenendo il testo originale intatto per le citazioni in UI; (3) il giudizio restava comunque negativo anche con il testo leggibile, portando a un secondo confronto mirato (stessa domanda, riformulata da "primo trimestre" a "Q1"), che ha isolato la causa reale: un disallineamento terminologico tra il linguaggio della domanda e quello del documento, non un problema di formato o di retrieval. La correzione finale ha aggiunto una nota esplicita di equivalenza terminologica ("Q1" = "primo trimestre", ecc.) sia al prompt del guardrail sia al prompt di sistema della generazione. Un dettaglio di processo rilevante: un primo test di questa correzione aveva dato esito falsamente negativo perché lo script diagnostico duplicava a mano il prompt del guardrail invece di richiamare la funzione reale di `generation.py` — la duplicazione era rimasta disallineata dalla correzione applicata al modulo vero. Lo script è stato corretto per richiamare sempre la funzione di produzione (`is_context_useful()`), eliminando alla radice il rischio di testare una logica diversa da quella effettivamente in esecuzione nell'applicazione.

**Falso negativo del giudice automatico RAGAS sulla metrica Faithfulness.** Trattato in dettaglio in sezione 8.2: un calo controintuitivo della faithfulness media dopo un fix che aveva *migliorato* il comportamento del guardrail ha portato a un'ispezione manuale dei singoli casi, rivelando che il giudice automatico (lo stesso modello locale relativamente piccolo usato per il resto della pipeline) produceva punteggi pari a zero anche su risposte verificabilmente corrette, incluso un caso di citazione testuale letterale della fonte. La correzione non ha toccato la pipeline applicativa (che si è dimostrata corretta), ma ha richiesto lo sviluppo di una metodologia di revisione umana tracciabile, con punteggi grezzi sempre conservati accanto a quelli corretti.

---

## 12. Limiti noti e sviluppi futuri

- **BM25 in-memory** non scala oltre qualche decina di migliaia di chunk; per dataset enterprise andrebbe sostituito con un indice persistente (Elasticsearch/OpenSearch).
- **Latenza su hardware CPU-only**: la pipeline esegue fino a tre chiamate sequenziali a Ollama per ogni domanda (query expansion, guardrail, generazione). Sull'hardware di sviluppo (CPU, nessuna GPU dedicata), il tempo di inferenza per una singola chiamata può superare i 30-60 secondi, portando il tempo di risposta end-to-end di una domanda a 1-2 minuti — significativamente più lento della stima iniziale di 5-10 secondi, corretta solo dopo aver misurato il comportamento reale (sezione 11). Su hardware con GPU dedicata o con modelli più piccoli (es. `phi3` invece di `llama3`) la latenza scenderebbe sensibilmente; una versione futura potrebbe anche parallelizzare le chiamate indipendenti o introdurre uno streaming progressivo della risposta.
- **Multi-documento e tabelle complesse**: la preservazione delle tabelle gestisce correttamente tabelle Markdown semplici, ma non tabelle annidate o su più pagine di un PDF scansionato — un'estensione naturale sarebbe l'integrazione con un parser PDF-aware (es. layout-aware extraction) prima della fase di chunking.
- **Affidabilità del giudice RAGAS locale**: come emerso in sezione 8.2, un modello locale relativamente piccolo usato come giudice automatico può produrre falsi negativi sulla metrica Faithfulness, anche su risposte verificabilmente corrette. La metodologia di revisione umana adottata (sezione 8.2) mitiga il problema ma non lo elimina strutturalmente; un giudice più capace (testato solo parzialmente in questo progetto) o un giudice esterno più affidabile resterebbero comunque preferibili per una valutazione di produzione su larga scala.
- **Dataset di valutazione**: esteso da 5 a 28 domande nel corso del progetto proprio per ottenere stime più solide e stressare casi limite specifici (valori presenti solo in tabella, terminologia divergente). Un dataset ulteriormente ampliato a 50+ domande, idealmente coprendo più documenti diversi, darebbe stime ancora più robuste, specialmente per le domande quantitativamente meno frequenti (es. quelle bloccate dal guardrail).

---

## 13. Conclusioni

Il progetto dimostra che è possibile costruire una pipeline RAG specializzata, misurabile e production-aware **senza alcuna dipendenza da servizi cloud a pagamento**, mantenendo al contempo le tecniche più avanzate dello stato dell'arte (contextual retrieval, hybrid search, reranking, query expansion, guardrail anti-allucinazione). Le scelte di design documentate in questa relazione — non solo *cosa* è stato implementato, ma *perché*, e quali compromessi sono stati accettati consapevolmente — sono pensate per essere discutibili e difendibili in un contesto tecnico, non solo per produrre una demo funzionante.

La pipeline è stata validata end-to-end, non solo a livello di singoli componenti: dall'ingestion del documento finanziario fino al calcolo delle quattro metriche RAGAS sul dataset esteso a 28 domande (sezione 8), passando per il debug sistematico di un'ampia gamma di problemi reali emersi solo in esecuzione — bug di import in librerie di terze parti, breaking change in API esterne, disallineamenti tra dataset e dominio dei dati, problemi di rete locale specifici di Windows, e infine la scoperta non banale di un falso negativo nella metrica di valutazione stessa (sezione 8.2) — la sezione 11 documenta l'intero percorso nel dettaglio. Quest'ultimo caso in particolare è significativo: non basta calcolare una metrica e riportarla, occorre anche saperla mettere in discussione quando il risultato è controintuitivo, isolarne la causa con un percorso diagnostico riproducibile, e correggerla in modo trasparente anziché nascondere o ignorare l'anomalia. È proprio questa distanza tra "il codice compila" e "il sistema funziona davvero, con numeri verificati e verificabili" il punto che la relazione vuole rendere visibile.

---

## Appendice — Struttura del repository

```
rag-assistant/
├── src/
│   ├── config.py            # parametri centralizzati (modelli, soglie, Qdrant, Ollama)
│   ├── chunking.py          # chunking sentence-aware + preservazione tabelle
│   ├── ollama_client.py     # client condiviso per l'endpoint OpenAI-compatible di Ollama
│   ├── ingest.py            # ingestion: chunking + contextual retrieval + embedding + upsert Qdrant
│   ├── retrieval.py         # query expansion + hybrid search + reranking
│   ├── generation.py        # guardrail Self-RAG + generazione con citazioni
│   └── pipeline.py          # orchestrazione end-to-end + logging/observability
├── evaluation/
│   ├── eval_dataset.json    # 28 domande di riferimento con ground truth
│   └── evaluate.py          # valutazione RAGAS (giudice e embedding 100% locali)
├── tests/
│   ├── test_chunking.py     # unit test del chunking, nessuna dipendenza esterna
│   └── test_pipeline.py     # test di integrazione retriever + generator, richiede servizi attivi
├── data/
│   └── report_finanziario.md  # documento finanziario di esempio (con tabella)
├── docs/
│   └── screenshot.png       # screenshot della UI, usato nel README
├── app.py                   # interfaccia Streamlit, con upload e indicizzazione live
├── debug_retrieval.py       # script diagnostico: ispeziona retrieval e guardrail per una query
├── inspect_results.py       # script diagnostico: ordina i risultati di una run per faithfulness
├── apply_manual_review.py   # applica e traccia correzioni manuali a falsi negativi del giudice
├── Dockerfile                # immagine dell'app Streamlit
├── docker-compose.yml         # Qdrant + app, pinnati e con healthcheck
├── start.bat / start.sh       # avvio one-click (verifica servizi, alza i container, apre il browser)
├── requirements.txt           # dipendenze pinnate con versioni esatte
├── .env.example                # variabili d'ambiente (nessuna API key richiesta)
├── LICENSE                     # MIT
└── README.md                   # presentazione del progetto per GitHub
```
