#!/usr/bin/env bash
# Arranca a API com o Python do .venv (evita uvicorn global sem dependências).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

# Auto-carrega .env, mas variáveis JÁ definidas no ambiente vencem o .env.
# Isso permite passar overrides inline:
#   RUNWAY_API_KEY=key_xxx ./run_api.sh
#   BG_REMOVAL_URL=http://other PORT=8002 ./run_api.sh
if [[ -f .env ]]; then
  echo "[run_api] loading .env (inline env vars take precedence)"
  while IFS= read -r line || [[ -n "$line" ]]; do
    # skip blank lines e comentários
    [[ -z "${line// }" ]] && continue
    [[ "$line" =~ ^[[:space:]]*# ]] && continue
    # divide na primeira =
    key="${line%%=*}"
    val="${line#*=}"
    # trim espaços da key
    key="${key// /}"
    # só aceita identificadores válidos (KEY=VAL, não export KEY=VAL)
    [[ "$key" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || continue
    # remove aspas externas do valor
    val="${val#[\"\']}"
    val="${val%[\"\']}"
    # só define se ainda não está no ambiente
    if [[ -z "${!key:-}" ]]; then
      export "$key=$val"
    fi
  done < .env
fi

if [[ ! -x .venv/bin/python ]]; then
  echo "Erro: .venv não existe. Corre primeiro: ./setup_runpod.sh"
  exit 1
fi

# Validações — falham cedo com mensagem clara em vez de morrer no meio
# do primeiro request com um traceback obscuro.
if [[ -z "${RUNWAY_API_KEY:-}" || "${RUNWAY_API_KEY}" == "key_REPLACE_ME" ]]; then
  echo "Erro: RUNWAY_API_KEY não está definida."
  echo "  Passa inline (recomendado, evita gravar token em disco):"
  echo "    RUNWAY_API_KEY=key_xxx ./run_api.sh"
  echo "  Ou exporta antes:"
  echo "    export RUNWAY_API_KEY=key_xxx && ./run_api.sh"
  exit 1
fi
if [[ -z "${BG_REMOVAL_URL:-}" ]]; then
  echo "Aviso: BG_REMOVAL_URL não está definida — o pipeline vai falhar quando"
  echo "       tentar produzir alpha. Define no .env ou no ambiente, ex.:"
  echo "         BG_REMOVAL_URL=http://localhost:8000/process-frame"
fi

if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "Erro: ffmpeg não encontrado no PATH. Corre: ./setup_runpod.sh"
  exit 1
fi

HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8000}"
WORKERS="${UVICORN_WORKERS:-1}"

echo "[run_api] motion-api"
echo "[run_api]   host=$HOST port=$PORT workers=$WORKERS"
echo "[run_api]   RUNWAY_MODEL=${RUNWAY_MODEL:-gen4_turbo}"
echo "[run_api]   BG_REMOVAL_URL=${BG_REMOVAL_URL:-<unset>}"
echo "[run_api]   OUTPUT_FPS=${OUTPUT_FPS:-20} OUTPUT_MAX_DIM=${OUTPUT_MAX_DIM:-384}"

exec .venv/bin/python -m uvicorn app.main:app \
  --host "$HOST" --port "$PORT" --workers "$WORKERS"
