# Streamlit app image. Configuration/secrets are injected at run time
# (e.g. `docker run --env-file .env ...`); never bake .env into the image.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
COPY configs ./configs
COPY prompts ./prompts
COPY scripts ./scripts
COPY data/sample ./data/sample
COPY sample_questions.txt ./

# Runtime data (index, results, review queue) should be a mounted volume.
RUN mkdir -p data/raw_pdfs data/processed data/chroma_db \
        storage/results storage/review_queue \
    && useradd --create-home appuser \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8503
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8503/_stcore/health')" || exit 1

CMD ["python", "-m", "streamlit", "run", "app/main.py", \
     "--server.port", "8503", "--server.address", "0.0.0.0"]
