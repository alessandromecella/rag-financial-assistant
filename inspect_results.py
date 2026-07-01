"""
Mostra le domande con faithfulness più bassa da un file di risultati
della valutazione, per capire dove il modello fatica di più.

Esecuzione senza argomenti (usa automaticamente il file più recente):
    python inspect_results.py

Oppure specificando un file preciso:
    python inspect_results.py evaluation/results/<nome_file>.json
"""
import json, sys, glob, os

if len(sys.argv) > 1:
    path = sys.argv[1]
else:
    files = glob.glob("evaluation/results/*.json")
    if not files:
        print("Nessun file di risultati trovato in evaluation/results/")
        sys.exit(1)
    path = max(files, key=os.path.getmtime)
    print(f"(nessun file specificato, uso il più recente: {path})\n")

with open(path, encoding="utf-8") as f:
    data = json.load(f)

rows = [r for r in data["per_question"] if not r.get("blocked")]
rows.sort(key=lambda r: r["faithfulness"])

print(f"--- {len(rows)} domande non bloccate, ordinate per faithfulness crescente ---\n")
for r in rows[:8]:
    print(f"{r['faithfulness']:.2f} | {r['question']}")
    if "answer" in r:
        print(f"     Risposta generata: {r['answer']}")
        print(f"     Contesti usati ({len(r.get('contexts', []))}):")
        for c in r.get("contexts", []):
            print(f"       - {c[:150]}")
    print()

blocked = [r for r in data["per_question"] if r.get("blocked")]
if blocked:
    print(f"\n--- {len(blocked)} domande bloccate dal guardrail ---")
    for r in blocked:
        print(f"  - {r['question']}")
