#!/usr/bin/env bash
# Instalação após git clone/pull — pensado para RunPod (Linux) ou VM similar.
# Uso: chmod +x setup_runpod.sh && ./setup_runpod.sh
#
# Este projeto NÃO requer torch/CUDA — toda a parte pesada de IA roda em
# serviços externos (Runway via API, bg-api via HTTP). Aqui só precisamos
# de Python + ffmpeg + libs Python leves.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

echo "==> [1/5] git pull"
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
  git pull --rebase --autostash || git pull
else
  echo "    Aviso: pasta não é um repositório git; a saltar git pull."
fi

echo "==> [2/5] ffmpeg presente?"
if ! command -v ffmpeg >/dev/null 2>&1; then
  echo "    ffmpeg NÃO encontrado. A tentar instalar via apt..."
  if command -v apt-get >/dev/null 2>&1; then
    sudo apt-get update -y
    sudo apt-get install -y --no-install-recommends ffmpeg
  else
    echo "    Erro: apt-get indisponível e ffmpeg ausente."
    echo "    Instala ffmpeg manualmente e re-executa este script."
    exit 1
  fi
else
  echo "    ffmpeg: $(ffmpeg -version 2>/dev/null | head -1)"
fi

echo "==> [3/5] venv (.venv)"
if [[ ! -d .venv ]]; then
  python3 -m venv .venv
fi
# shellcheck source=/dev/null
source .venv/bin/activate

echo "==> [4/5] pip + requirements.txt"
python -m pip install --upgrade pip wheel
pip install -r requirements.txt

echo "==> [5/5] concluído"
echo ""
echo "Variáveis de ambiente OBRIGATÓRIAS antes de arrancar:"
echo "  export RUNWAY_API_KEY=key_..."
echo "  export BG_REMOVAL_URL=http://localhost:8000/process-frame"
echo "    (ou a URL pública do bg-api se estiver noutro pod)"
echo ""
echo "Variáveis OPCIONAIS:"
echo "  export RUNWAY_MODEL=gen4_turbo        # gen4_turbo | gen4 | gen3a_turbo"
echo "  export OUTPUT_FPS=20                  # 15-24"
echo "  export OUTPUT_MAX_DIM=384             # 256/384/512"
echo "  export BG_REMOVAL_PARALLEL=2          # ajusta à capacidade do bg-api"
echo "  export PORT=8001                      # se 8000 estiver em uso pelo bg-api"
echo ""
echo "Arrancar a API (usa SEMPRE o venv — não uses o uvicorn do sistema):"
echo "  ./run_api.sh"
echo "  # ou:"
echo "  .venv/bin/python -m uvicorn app.main:app --host 0.0.0.0 --port 8000"
echo ""
echo "Na RunPod, expõe a porta no template / mapeamento HTTP."
