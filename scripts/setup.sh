#!/bin/bash
# VoiceBot Setup Script
# Run: bash scripts/setup.sh

set -e

echo "=================================================="
echo "  VoiceBot Customer Support — Setup"
echo "=================================================="

# 1. Create virtual env
echo "[1/5] Creating virtual environment..."
python -m venv venv
source venv/bin/activate

# 2. Upgrade pip
echo "[2/5] Upgrading pip..."
pip install --upgrade pip -q

# 3. Install dependencies
echo "[3/5] Installing dependencies..."
pip install -r requirements.txt -q

# 4. Generate dataset
echo "[4/5] Generating intent training dataset..."
python -c "from data.dataset import generate_dataset; generate_dataset()"

# 5. Train intent classifier
echo "[5/5] Training intent classifier (this takes ~5-10 mins with GPU)..."
python nlp/train_intent.py

echo ""
echo "=================================================="
echo "  Setup complete!"
echo "  Start API with: bash scripts/run_api.sh"
echo "=================================================="
