# syntax=docker/dockerfile:1.7
# Inference image only. Training deps (tensorflow, matplotlib) stay in requirements.txt.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    TMPDIR=/tmp \
    CHECKPOINT_PATH=/app/artifacts/lstm_150.pt

RUN apt-get update && apt-get install -y --no-install-recommends \
        libglib2.0-0 \
        libgl1 \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin appuser

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-serve.txt

# Pose models are not in the wheel. Download them while the root filesystem is still writable.
RUN python -c "from mediapipe.python.solutions import download_utils as d; d.download_oss_model('mediapipe/modules/pose_landmark/pose_landmark_lite.tflite'); d.download_oss_model('mediapipe/modules/pose_landmark/pose_landmark_heavy.tflite')"

COPY --chown=appuser:appuser app.py label_mapping.json ./
COPY --chown=appuser:appuser src ./src
COPY --chown=appuser:appuser templates ./templates
COPY --chown=appuser:appuser data/cleaned_data.csv ./data/cleaned_data.csv
COPY --chown=appuser:appuser artifacts/lstm_150.pt artifacts/metadata.json ./artifacts/

RUN chown -R appuser:appuser /app

USER 10001
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"]

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
