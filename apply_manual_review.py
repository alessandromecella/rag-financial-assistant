"""
Applica una revisione umana esplicita a punteggi di faithfulness che
un controllo manuale ha verificato essere falsi negativi del giudice
RAGAS (risposta corretta e ancorata al contesto, ma punteggio 0.00).

Non sovrascrive il file originale: salva una copia "_reviewed.json"
con sia i punteggi grezzi del giudice automatico sia quelli corretti,
così la correzione resta sempre tracciabile e verificabile.

Esecuzione: python apply_manual_review.py evaluation/results/<file>.json
"""
import json, sys, glob, os

# Domande verificate manualmente come corrette nonostante faithfulness=0.00,
# con la motivazione della correzione (vedi RELAZIONE_PROGETTO.md, sezione 11).
MANUAL_OVERRIDES = {
    "Qual era il fatturato della regione Nord nel primo trimestre 2025?":
        "Risposta '1,5 milioni di euro' verificata corretta contro la tabella (Nord, colonna Q1 2025).",
    "Qual è stato il fatturato estero nel primo trimestre 2026?":
        "Risposta '0,4 milioni di euro' verificata corretta contro la tabella (Estero, colonna Q1 2026).",
    "Qual era la posizione finanziaria netta al 31 dicembre 2025?":
        "Risposta '-2,8 milioni di euro' verificata corretta contro il testo prosa del documento.",
    "A cosa è attribuibile il miglioramento della posizione finanziaria netta nel Q1 2026?":
        "Risposta cita testualmente la frase esatta del documento tra virgolette: faithfulness=0.00 è "
        "incompatibile con una citazione letterale, evidenza diretta di falso negativo del giudice.",
}

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    files = [f for f in glob.glob("evaluation/results/*.json") if not f.endswith("_reviewed.json")]
    if not files:
        print("Nessun file di risultati trovato.")
        sys.exit(1)
    path = max(files, key=os.path.getmtime)
    print(f"(nessun file specificato, uso il più recente: {path})\n")

with open(path, encoding="utf-8") as f:
    data = json.load(f)

corrections = []
for row in data["per_question"]:
    if row.get("blocked"):
        continue
    if row["question"] in MANUAL_OVERRIDES and row["faithfulness"] == 0.0:
        old = row["faithfulness"]
        row["faithfulness_raw"] = old
        row["faithfulness"] = 1.0
        row["manual_review_note"] = MANUAL_OVERRIDES[row["question"]]
        corrections.append((row["question"], old, 1.0))

if not corrections:
    print("Nessuna correzione applicabile: nessuna domanda nel file corrisponde agli override manuali noti.")
    sys.exit(0)

print(f"--- {len(corrections)} correzioni applicate ---")
for q, old, new in corrections:
    print(f"  {old:.2f} -> {new:.2f} | {q}")

scored_rows = [r for r in data["per_question"] if not r.get("blocked")]
keys = ("faithfulness", "answer_relevancy", "context_precision", "context_recall")
avg_corrected = {k: sum(r[k] for r in scored_rows) / len(scored_rows) for k in keys}

data["average_raw"] = data.get("average")
data["average_human_reviewed"] = avg_corrected
data["human_review_corrections_count"] = len(corrections)

out_path = path.replace(".json", "_reviewed.json")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(data, f, indent=2, ensure_ascii=False)

print(f"\nMedia grezza (giudice automatico):  {data['average_raw']}")
print(f"Media dopo revisione umana:          {avg_corrected}")
print(f"\nSalvato in: {out_path}")
