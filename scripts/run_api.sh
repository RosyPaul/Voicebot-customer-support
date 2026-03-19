#!/bin/bash
# Start the VoiceBot FastAPI server
# Run: bash scripts/run_api.sh

set -e

# Activate venv if present
[ -d "venv" ] && source venv/bin/activate

echo "Starting VoiceBot API..."
echo "Docs available at: http://localhost:8000/docs"
echo ""

python -m uvicorn api.app:app \
  --host 0.0.0.0 \
  --port 8000 \
  --reload \
  --log-level info
