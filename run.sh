#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

if [ ! -f ".env" ] && [ -f ".env.example" ]; then
  cp .env.example .env
  echo "Created .env from .env.example (100% local, zero API keys required)."
fi

# 1. Setup backend Python environment if needed
if [ ! -d "backend/.venv" ]; then
  echo "Creating Python virtual environment..."
  python3 -m venv backend/.venv
  backend/.venv/bin/pip install --upgrade pip -q
  backend/.venv/bin/pip install -r backend/requirements.txt
  echo "Install local ML stack anytime with: backend/.venv/bin/pip install -r backend/requirements-ml.txt"
fi

# 2. Build frontend static assets if missing or outdated
if [ ! -d "frontend/node_modules" ]; then
  echo "Installing frontend dependencies..."
  (cd frontend && npm install --no-audit --no-fund)
fi

if [ ! -d "frontend/dist" ]; then
  echo "Building frontend..."
  (cd frontend && npm run build)
fi

echo ""
echo "Starting NAMI (100% Local Open-Source AI) on http://localhost:8000"
echo "Admin portal: http://localhost:8000/admin"
echo "Local LLM:    Ollama Qwen3 (run 'ollama pull qwen3:1.7b' or 'ollama pull qwen3:0.6b')"
echo "Press Ctrl+C to stop."
echo ""

cd backend
exec .venv/bin/uvicorn app.main:app --host "${HOST:-0.0.0.0}" --port "${PORT:-8000}"
