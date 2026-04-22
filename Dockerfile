# Slim Python base — no torch/CUDA needed for the Runway-only pipeline.
# When we add the WAN local backend, switch to pytorch/pytorch:*-cuda*-runtime
# and add torch to requirements.txt.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    VIDEO_BACKEND=runway \
    RUNWAY_MODEL=gen4_turbo

RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY app ./app
COPY run_api.sh setup_runpod.sh ./
RUN chmod +x run_api.sh setup_runpod.sh

EXPOSE 8000

# In Docker we already have a venv-equivalent (the system python with deps
# installed at build time). run_api.sh expects .venv/bin/python — symlink so
# the same script works in both flows (bare metal venv + container).
RUN mkdir -p .venv/bin && ln -sf "$(which python)" .venv/bin/python

CMD ["./run_api.sh"]
