from dataclasses import dataclass, field
from src.ollama_client import chat

SYSTEM_PROMPT = ("Sei un assistente finanziario. Rispondi SOLO usando il contesto fornito. "
                 "Cita ogni affermazione con [n]. Se non sai, dillo chiaramente. "
                 "Nota: 'Q1'='primo trimestre', 'Q2'='secondo trimestre', 'Q3'='terzo trimestre', "
                 "'Q4'='quarto trimestre' - trattali sempre come sinonimi equivalenti.")

# Stessa nota inclusa nel prompt del guardrail: il modello piccolo locale non collega
# affidabilmente "Q1" e "primo trimestre" senza un hint esplicito (diagnosticato in fase
# di valutazione - vedi RELAZIONE_PROGETTO.md sezione 11).

_QUARTER_NOTE = ("Nota: nei documenti finanziari 'Q1'='primo trimestre', 'Q2'='secondo trimestre', "
                 "'Q3'='terzo trimestre', 'Q4'='quarto trimestre' - sono sinonimi equivalenti, "
                 "non termini diversi.")

@dataclass
class Answer:
    text: str
    sources: list = field(default_factory=list)
    prompt_tokens: int = 0
    completion_tokens: int = 0
    blocked: bool = False

def _table_to_sentences(table_text):
    """
    Converte una tabella Markdown in frasi piane del tipo
    'Regione: Nord; Fatturato Q1 2025: 1.5M; Variazione: +20%.'
 
    Usato SOLO per il testo inviato al modello (guardrail e generazione):
    il testo originale della tabella resta intatto nel payload Qdrant e
    viene mostrato all'utente nelle citazioni in UI, garantendo che le
    fonti citate siano sempre fedeli al documento originale.
    """
    lines = [l.strip() for l in table_text.strip().split("\n") if l.strip()]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in lines]
    # rimuove le righe separatore (es. |---|---|)
    rows = [r for r in rows if not all(set(cell) <= set("-: ") for cell in r)]
    if len(rows) < 2:
        return table_text
    header, data_rows = rows[0], rows[1:]
    sentences = []
    for row in data_rows:
        parts = [f"{header[i]}: {row[i]}" for i in range(min(len(header), len(row)))]
        sentences.append("; ".join(parts) + ".")
    return " ".join(sentences)

def _context_block(chunks):
    """Costruisce il blocco di contesto per il prompt, convertendo le tabelle in frasi leggibili."""
    parts = []
    for i, c in enumerate(chunks, 1):
        text = _table_to_sentences(c.text) if c.is_table else c.text
        parts.append(f"[{i}] (fonte: {c.source})\n{text}")
    return "\n\n".join(parts)

def is_context_useful(query, chunks):
    """
    Guardrail Self-RAG: chiede al modello se il contesto e' sufficiente
    per rispondere prima di procedere con la generazione.
    Blocca preventivamente le risposte quando il contesto e' assente o
    irrilevante, riducendo il rischio di allucinazioni su dati finanziari.
    """
    if not chunks:
        return False
    prompt = (f"Contesto:\n{_context_block(chunks)}\n\nDomanda: {query}\n\n{_QUARTER_NOTE}\n\n"
              "Il contesto contiene informazioni sufficienti per rispondere correttamente? Rispondi solo SI o NO.")
    text, _ = chat([{"role": "user", "content": prompt}])
    return text.strip().upper().startswith("S")

def generate_answer(query, chunks):
    if not chunks or not is_context_useful(query, chunks):
        return Answer(
            text="Non ho trovato informazioni sufficienti e affidabili nella documentazione per rispondere con certezza. Evito di generare una risposta per non rischiare allucinazioni.",
            blocked=True,
        )
    user_prompt = f"Contesto:\n{_context_block(chunks)}\n\nDomanda: {query}\n\nRispondi citando [n]."
    text, usage = chat([
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ])
    pt = getattr(usage, "prompt_tokens", 0) if usage else 0
    ct = getattr(usage, "completion_tokens", 0) if usage else 0
    return Answer(text=text, sources=chunks, prompt_tokens=pt, completion_tokens=ct)
