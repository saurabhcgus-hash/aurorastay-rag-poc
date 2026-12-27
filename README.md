# AuroraStay QnA: internal RAG proof of concept

Hotel staff ask a question in plain English and get an answer grounded only in four AuroraStay policy documents, with the source passages beside it. When the documents do not establish an answer, the assistant says so and names who to ask.

## Architecture

Streamlit UI (8501) -> Flask API (5000) -> hybrid retrieval (FAISS + BM25 + cross-encoder) -> Qwen3-4B -> grounding guard (NLI + number check)

| Path | Purpose |
|---|---|
| `backend/app.py` | Flask API: `GET /health`, `POST /ask` |
| `backend/rag_core.py` | Retrieval, generation, grounding guard, RAG function |
| `backend/build_index.py` | PDF extraction and chunking used to build the index |
| `backend/model_store.py` | Downloads the open models and checks SHA-256 |
| `backend/index/` | FAISS index and JSON chunk metadata |
| `frontend/app.py` | Streamlit interface |

## Run with Docker

    docker compose up --build

Then open http://localhost:8501. The first start downloads about 3.4 GB of open models into a volume. Allow 8 GB of memory.

## Run without Docker

    bash scripts/start_all.sh

## Run in GitHub Codespaces

Create a codespace on `main`. It installs the requirements and starts both services. In the **Ports** tab, set port 5000 to *Public* to get a forwarded URL that other tools can call.

## Example request

    curl -X POST http://localhost:5000/ask -H "Content-Type: application/json" -d '{"question": "What is the pet fee at ASH-ATL Midtown?"}'

## Environment variables

| Variable | Service | Default | Meaning |
|---|---|---|---|
| `BACKEND_URL` | frontend | `http://localhost:5000` | Address of the Flask API |
| `PORT`, `HOST` | backend | `5000`, `0.0.0.0` | Listening address |
| `INDEX_DIR`, `MODEL_DIR` | backend | `index`, `models` | Index and model folders |
| `GPU_LAYERS` | backend | `0` | Model layers to place on a GPU, `-1` for all |
| `MAX_QUESTION_CHARS` | backend | `600` | Longest accepted question |

## Limitations

- Internal proof of concept. It has no sign-in, so do not expose it to guests or the open internet beyond a short test.
- The property matrix covers 6 of 18 properties. Live property profiles, reservation confirmations and signed contracts always take precedence.
- Known issues from the held-out test: an answer can leave out an amount or condition that is present in its sources, and one agency-booking answer was wrong. Staff must read the passages shown with each answer.
- It does not replace emergency procedures, legal advice or a manager's approval.
