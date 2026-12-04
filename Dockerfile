# Production Container for Kinetic Lyric Studio (Adobe Capture Harmony + Whisper + FFmpeg)
# Deployable to Hugging Face Spaces (Docker, port 7860), Render, Fly.io, Railway, or Cloud Run.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.hf_cache \
    PORT=7860

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    fonts-dejavu-core \
    fonts-liberation \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-studio.txt .
RUN pip install --no-cache-dir -r requirements-studio.txt

# Pre-warm faster-whisper tiny & base CPU INT8 models into image for instant cold starts
RUN python3 -c "from faster_whisper import WhisperModel; WhisperModel('tiny', device='cpu', compute_type='int8'); WhisperModel('base', device='cpu', compute_type='int8')"

COPY generator/ ./generator/
RUN mkdir -p /app/output

EXPOSE 7860
CMD ["sh", "-c", "python3 -m generator.studio_server --host 0.0.0.0 --port ${PORT:-7860}"]
