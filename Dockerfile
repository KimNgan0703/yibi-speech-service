FROM python:3.11-slim

# ffmpeg: yt-dlp needs it to merge/convert downloaded media (PyAV ships its own libraries for decoding).
RUN apt-get update \
 && apt-get install -y --no-install-recommends ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && useradd --system --uid 10001 --create-home speech

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app

# Whisper models are downloaded on first start into /models (a volume), so they survive image updates.
ENV HF_HOME=/models \
    WHISPER_MODEL=base \
    WHISPER_DEVICE=cpu \
    WHISPER_COMPUTE=int8 \
    MOCKTEST_WORK_DIR=/app/mocktest-jobs \
    PYTHONUNBUFFERED=1
RUN mkdir -p /models /app/mocktest-jobs && chown -R speech /models /app
USER speech

EXPOSE 8001
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8001/health', timeout=4)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8001", "--proxy-headers"]
