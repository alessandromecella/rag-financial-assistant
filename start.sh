#!/usr/bin/env bash
echo "===================================="
echo "  RAG Finanziario Locale - Avvio"
echo "===================================="
echo

echo "[1/3] Verifico che Ollama sia attivo su localhost:11434..."
if ! curl -s -o /dev/null --max-time 2 http://localhost:11434; then
    echo
    echo "ATTENZIONE: Ollama non risulta attivo."
    echo "Aprilo con 'ollama serve' in un altro terminale, poi rilancia questo script."
    exit 1
fi
echo "      Ollama OK."

echo "[2/3] Avvio container Docker (Qdrant + App)..."
if ! docker compose up -d; then
    echo
    echo "ERRORE: Docker Compose ha restituito un errore. Controlla che Docker sia avviato."
    exit 1
fi

echo "[3/3] Attendo che l'app sia pronta su http://localhost:8501 ..."
ready=false
for i in $(seq 1 30); do
    if curl -s -o /dev/null -w "%{http_code}" --max-time 2 http://localhost:8501 | grep -q "200"; then
        ready=true
        break
    fi
    sleep 1
done
if [ "$ready" = true ]; then
    echo "      App pronta."
else
    echo "      L'app non ha risposto entro 30 secondi, provo comunque ad aprire il browser."
fi

if command -v open >/dev/null 2>&1; then
    open http://localhost:8501          # macOS
elif command -v xdg-open >/dev/null 2>&1; then
    xdg-open http://localhost:8501      # Linux
else
    echo "Apri manualmente: http://localhost:8501"
fi

echo
echo "Fatto. Per fermare tutto: docker compose down"
