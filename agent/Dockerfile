# Daily Music Agent - one-shot runner container.
# Runs daily_song.py once and exits. Scheduled via Task Scheduler / cron with:
#   docker compose run --rm agent
FROM nvidia/cuda:12.6.0-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

# PyTorch with CUDA 12.6, then the agent's Python deps.
RUN pip3 install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cu126
RUN pip3 install --no-cache-dir \
        diffusers transformers accelerate safetensors Pillow requests

WORKDIR /app
COPY daily_song.py .

CMD ["python3", "daily_song.py"]
