FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    INDEX_DIR=/app/index \
    MODEL_DIR=/models \
    PORT=5000

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY model_store.py rag_core.py build_index.py app.py ./
COPY index ./index

# Run as an ordinary user. Model files are downloaded once into the /models volume and checked by SHA-256.
RUN useradd --create-home aurora && mkdir -p /models && chown aurora /models
USER aurora
VOLUME /models

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=600s CMD curl -fsS http://localhost:5000/health || exit 1
CMD ["python", "app.py"]
