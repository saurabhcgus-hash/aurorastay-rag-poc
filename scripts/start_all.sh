#!/usr/bin/env bash
# Install the requirements if needed, then start the Flask API and the Streamlit UI.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m pip install -q -r backend/requirements.txt -r frontend/requirements.txt
export MODEL_DIR="${MODEL_DIR:-$PWD/models}"
(cd backend && nohup python app.py > ../backend.log 2>&1 &)
(cd frontend && BACKEND_URL="${BACKEND_URL:-http://localhost:5000}" nohup streamlit run app.py --server.address=0.0.0.0 --server.port=8501 --server.headless=true --browser.gatherUsageStats=false > ../frontend.log 2>&1 &)
echo "Backend: http://localhost:5000/health   UI: http://localhost:8501"
