@echo off
title RAG Finanziario - Avvio
echo ====================================
echo   RAG Finanziario Locale - Avvio
echo ====================================
echo.

echo [1/3] Verifico che Ollama sia attivo su 127.0.0.1:11434...
powershell -NoProfile -Command "try { Invoke-WebRequest -Uri 'http://127.0.0.1:11434' -UseBasicParsing -TimeoutSec 3 | Out-Null; exit 0 } catch { Write-Host $_.Exception.Message; exit 1 }"
if errorlevel 1 (
    echo.
    echo ATTENZIONE: Ollama non risulta attivo.
    echo Aprilo con 'ollama serve' in un altro terminale, poi rilancia questo script.
    pause
    exit /b 1
)
echo       Ollama OK.

echo [2/3] Avvio container Docker (Qdrant + App)...
docker compose up -d
if errorlevel 1 (
    echo.
    echo ERRORE: Docker Compose ha restituito un errore. Controlla che Docker Desktop sia avviato.
    pause
    exit /b 1
)

echo [3/3] Attendo che l'app sia pronta su http://127.0.0.1:8501 ...
powershell -NoProfile -Command "$ok=$false; for ($i=0; $i -lt 30; $i++) { try { $r = Invoke-WebRequest -Uri 'http://127.0.0.1:8501' -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok=$true; break } } catch {}; Start-Sleep -Seconds 1 }; if (-not $ok) { exit 1 }"
if errorlevel 1 (
    echo       L'app non ha risposto entro 30 secondi, provo comunque ad aprire il browser.
) else (
    echo       App pronta.
)

start http://localhost:8501

echo.
echo Fatto. Per fermare tutto: docker compose down
pause
