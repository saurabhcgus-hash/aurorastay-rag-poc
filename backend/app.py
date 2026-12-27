"""AuroraStay QnA backend: a small Flask API around the RAG pipeline."""
import logging
import os
import threading
import time

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from model_store import fetch_model
from rag_core import load_pipeline

INDEX_DIR = os.getenv("INDEX_DIR", "index")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
MAX_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "600"))

app = Flask(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
state = {"rag": None, "error": None}
one_at_a_time = threading.Lock()                       # the language model serves one question at a time


def load():
    """Load the index and the models in the background, so /health can report progress."""
    try:
        state["rag"] = load_pipeline(INDEX_DIR, MODEL_DIR, fetch_model)
        app.logger.info("Pipeline ready with %d chunks", len(state["rag"].retriever.chunks))
    except Exception as error:                          # report the failure through /health instead of crashing silently
        state["error"] = type(error).__name__
        app.logger.exception("Pipeline failed to load")


@app.get("/")
def home():
    return jsonify(service="AuroraStay QnA API", scope="internal proof of concept", routes=["GET /health", "POST /ask"])


@app.get("/health")
def health():
    """Return 200 when ready, 503 while loading, 500 if loading failed."""
    if state["error"]:
        return jsonify(status="failed", error=state["error"]), 500
    if state["rag"] is None:
        return jsonify(status="loading"), 503
    return jsonify(status="ok", chunks=len(state["rag"].retriever.chunks), generator="Qwen3-4B-Q4_K_M")


@app.post("/ask")
def ask():
    """Validate the question, run retrieval and generation, and return the answer with its evidence."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("question"), str):
        return jsonify(error="Send JSON with a text field named 'question'."), 400
    question = payload["question"].strip()
    if len(question) < 5 or len(question) > MAX_CHARS:
        return jsonify(error=f"The question must be between 5 and {MAX_CHARS} characters."), 400
    if state["rag"] is None:
        return jsonify(error="The service is still loading. Try again shortly."), 503
    started = time.time()
    with one_at_a_time:
        result = state["rag"].ask(question)
    result["seconds"] = round(time.time() - started, 1)
    app.logger.info("status=%s seconds=%s", result["status"], result["seconds"])      # question text is never logged
    return jsonify(result)


@app.errorhandler(Exception)
def unexpected(error):
    """Return clear JSON errors without internal details."""
    if isinstance(error, HTTPException):
        return jsonify(error=error.description), error.code
    app.logger.exception("Unhandled error")
    return jsonify(error="The question could not be processed. Please try again."), 500


if __name__ == "__main__":
    from waitress import serve
    threading.Thread(target=load, daemon=True).start()
    serve(app, host=os.getenv("HOST", "0.0.0.0"), port=int(os.getenv("PORT", "5000")), threads=4, channel_timeout=600)
