# 🎙️ VoiceBot — AI-Powered Customer Support Automation

A production-ready, end-to-end voice bot system that handles customer support queries through speech interaction. The system accepts voice input, understands customer intent, generates contextual responses, and speaks back — fully automated with session memory.

---

## 📐 Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CLIENT (Browser / API)                      │
│              Microphone Input OR Uploaded Audio File            │
└────────────────────────────┬────────────────────────────────────┘
                             │  HTTP POST /voicebot (WAV/MP3/WebM)
                             ▼
┌─────────────────────────────────────────────────────────────────┐
│                    FastAPI REST Layer                           │
│  /transcribe  /predict-intent  /generate-response  /synthesize │
│                  ↕  /voicebot (unified)  ↕                     │
└────────────────────────────┬────────────────────────────────────┘
                             │
          ┌──────────────────┼──────────────────────┐
          │                  │                       │
          ▼                  ▼                       ▼
┌─────────────────┐ ┌─────────────────┐  ┌──────────────────────┐
│   ASR Module    │ │  NLP Module     │  │   Response Module    │
│                 │ │                 │  │                      │
│  Groq API       │ │  DistilBERT     │  │  Context-aware       │
│  Whisper        │ │  Fine-tuned     │  │  Template Mapping    │
│  large-v3       │ │  11 intents     │  │  + Session Memory    │
│                 │ │  93% accuracy   │  │                      │
│  audio → text   │ │  text → intent  │  │  intent → response   │
│  ~1.5s latency  │ │  + confidence   │  │  with history        │
└────────┬────────┘ └────────┬────────┘  └──────────┬───────────┘
         │                   │                       │
         └──────────────────▼──────────────────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │     TTS Module      │
                  │                     │
                  │  Edge TTS           │
                  │  Jenny Neural Voice │
                  │  response → MP3     │
                  └──────────┬──────────┘
                             │
                             ▼
                  ┌─────────────────────┐
                  │   Audio Response    │
                  │   (MP3 stream)      │
                  └─────────────────────┘
```

### Session Memory Flow
```
Request 1 → New session created → history saved to logs/sessions/
Request 2 → Session loaded → history passed to response generator
Request 3 → Context-aware response based on full conversation history
Browser closes → Session file deleted via /end-session endpoint
```

---

## 🎯 Supported Intents (11 total)

| Intent | Example Query |
|--------|--------------|
| `order_status` | "Where is my package?" |
| `cancel_order` | "I want to cancel my order" |
| `request_refund` | "I need a refund for a damaged item" |
| `subscription_upgrade` | "I want to upgrade to premium" |
| `subscription_cancel` | "Please cancel my subscription" |
| `billing_inquiry` | "Why did my payment fail?" |
| `technical_support` | "The app keeps crashing" |
| `account_password_reset` | "I forgot my password" |
| `product_information` | "What are the features of the Pro plan?" |
| `general_greeting` | "Hello, I need help" |
| `gratitude` | "Thank you so much for your help" |

---

## ⚙️ Setup Instructions

### Prerequisites
- Python 3.9+
- CUDA-capable GPU (recommended) or CPU
- ffmpeg installed and in PATH
- Groq API key (free at https://console.groq.com)

```bash
# Install ffmpeg (Windows)
winget install ffmpeg

# Install ffmpeg (Ubuntu)
sudo apt install ffmpeg

# Install ffmpeg (macOS)
brew install ffmpeg
```

### 1. Clone & Install

```bash
git clone <your-repo-url>
cd voicebot

python -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Configure Environment

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```

Get your free Groq API key at: https://console.groq.com

### 3. Generate Dataset & Train Model

```bash
# Generate the intent training dataset (1523 samples, 11 intents)
python data/dataset.py

# Train the DistilBERT intent classifier (~5-10 min with GPU)
python nlp/train_intent.py
```

### 4. Start the API

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

Interactive API docs: **http://localhost:8000/docs**

Browser UI: **http://localhost:8000**

### 5. Run Tests

```bash
pytest tests/ -v
```

### 6. Generate Evaluation Plots

```bash
python evaluation/evaluate.py
# Outputs saved to evaluation/plots/
```

---

## 🔌 API Reference

### `GET /health`
Service health check.

```json
{
  "status": "ok",
  "version": "1.0.0",
  "modules": {
    "asr": "ready",
    "intent": "ready",
    "response": "ready",
    "tts": "ready"
  }
}
```

---

### `POST /transcribe`
Convert audio to text using Groq Whisper large-v3.

**Request:** `multipart/form-data` — `file`: audio file (WAV, MP3, WebM)

**Response:**
```json
{
  "request_id": "a3f9c1b2d4e5",
  "text": "where is my order?",
  "duration_s": 2.1,
  "latency_s": 1.54,
  "language": "en",
  "model": "groq/whisper-large-v3"
}
```

**cURL:**
```bash
curl -X POST http://localhost:8000/transcribe \
  -F "file=@my_audio.wav"
```

---

### `POST /predict-intent`
Classify intent from text with confidence score.

**Request:** `application/x-www-form-urlencoded` — `text`: string

**Response:**
```json
{
  "request_id": "b7e2a1c3d9f0",
  "intent": "order_status",
  "confidence": 0.9312,
  "is_confident": true,
  "all_scores": {
    "order_status": 0.9312,
    "cancel_order": 0.0089,
    ...
  },
  "latency_ms": 46.2
}
```

**cURL:**
```bash
curl -X POST http://localhost:8000/predict-intent \
  -d "text=where is my order?"
```

---

### `POST /generate-response`
Generate a customer support response for a given intent.

**Request:** `application/json`
```json
{
  "intent": "order_status",
  "confidence": 0.93,
  "original_text": "Where is my package?"
}
```

**cURL:**
```bash
curl -X POST http://localhost:8000/generate-response \
  -H "Content-Type: application/json" \
  -d '{"intent": "order_status", "confidence": 0.93}'
```

---

### `POST /synthesize`
Convert text to speech (returns MP3 audio stream).

**Request:** `application/x-www-form-urlencoded` — `text`: string

**cURL:**
```bash
curl -X POST http://localhost:8000/synthesize \
  -d "text=Hello, your order is on its way!" \
  --output response.mp3
```

---

### `POST /voicebot` ⭐ Unified Pipeline
Full audio-in → audio-out pipeline with session memory.

**Request:** `multipart/form-data`
- `file`: audio file (WAV, MP3, WebM)
- `session_id`: (optional) existing session ID for conversation continuity

**Response:** `audio/mpeg` binary stream

**Response Headers:**
```
X-Request-ID: a3f9c1b2d4e5
X-Transcript: where is my order?
X-Intent: order_status
X-Confidence: 0.9312
X-Total-Latency-S: 4.94
X-Response-Text: I can help you check your order status...
X-Session-ID: abc123def456
```

**Python:**
```python
import requests

session_id = None

# Turn 1
with open("query.wav", "rb") as f:
    resp = requests.post(
        "http://localhost:8000/voicebot",
        files={"file": ("query.wav", f, "audio/wav")},
        data={"session_id": session_id}
    )

session_id = resp.headers.get("X-Session-ID")
print("Intent:", resp.headers["X-Intent"])
print("Latency:", resp.headers["X-Total-Latency-S"], "s")

with open("response.mp3", "wb") as f:
    f.write(resp.content)
```

---

## 📊 Model Choices & Justification

### ASR: Groq API — Whisper large-v3
- **Why Whisper:** Production-grade open-source ASR model by OpenAI, trained on 680,000 hours of multilingual audio. Most robust to accents, background noise, and incomplete sentences.
- **Why Groq:** Running Whisper locally on consumer GPU (GTX 1650) takes 8-13 seconds per query. Groq's LPU hardware reduces this to ~1.5 seconds — meeting the sub-5-second latency requirement. Groq is completely free.
- **Why large-v3:** Higher accuracy than small/base variants. Critical for correct intent classification downstream.
- **WER:** Typically 2-5% on clear speech queries.

### Intent Classification: DistilBERT fine-tuned
- **Why DistilBERT:** 40% smaller and 60% faster than BERT while retaining 97% of performance. ~46ms inference on GPU vs ~200ms for full BERT. Critical for meeting latency requirements.
- **Why fine-tuning:** DistilBERT was pre-trained on 3.3B words — it already understands English. Fine-tuning on our 1,523 customer support examples teaches it only the specific task of distinguishing our 11 intents.
- **Training data:** 1,523 hand-crafted examples across 11 intents (~138 per intent). 80/10/10 train/val/test split with stratification.
- **Results:** 93% accuracy, 0.93 F1 weighted on test set.

### Response Generation: Context-aware Template Mapping
- **Why templates over LLM:** Deterministic, no hallucination risk, <1ms latency. For customer support, reliability > creativity.
- **Session memory:** Conversation history stored in JSON files per session. Context passed to response generator for follow-up handling (order IDs, vague follow-ups, repeated intents).
- **Smart fallback:** Context-aware fallback based on previous intent rather than generic error messages.

### TTS: Microsoft Edge TTS — Jenny Neural
- **Why Edge TTS:** Natural neural voice quality using Microsoft's WaveNet-based synthesis. Free, no API key required, <2 second response time.
- **Why Jenny Neural:** Warm, friendly voice appropriate for customer support context. American English, clear pronunciation.
- **Alternative:** gTTS available as fallback via config change.

---

## 📈 Evaluation Metrics

### Intent Classifier (Test Set)
```
Accuracy:          0.9300
F1 (weighted):     0.9312
Precision:         0.9341
Recall:            0.9300
Training samples:  1218
Test samples:      153
Intents:           11
```

### Per-class metrics available in:
```
evaluation/plots/confusion_matrix.png
evaluation/plots/per_class_metrics.png
models/intent_classifier/eval_metrics.json
```

### ASR (Groq Whisper large-v3)
```
Model:  whisper-large-v3
WER:    ~3-5% on clear speech
Latency: ~1.5s average
```

---

## ⚡ Performance

| Stage | Latency |
|-------|---------|
| Audio conversion (ffmpeg) | ~0.3s |
| ASR (Groq Whisper large-v3) | ~1.5s |
| Intent classification (DistilBERT GPU) | ~50ms |
| Response generation (template) | <1ms |
| TTS (Edge TTS Jenny Neural) | ~2.0s |
| **End-to-end total** | **~4-5s** ✅ |

---

## 🗂️ Project Structure

```
voicebot/
├── asr/
│   └── asr_module.py          # Groq Whisper ASR + local fallback
├── nlp/
│   ├── intent_classifier.py   # DistilBERT inference
│   └── train_intent.py        # Fine-tuning script
├── tts/
│   └── tts_module.py          # Edge TTS + gTTS fallback
├── response/
│   └── response_generator.py  # Context-aware response generation
├── api/
│   ├── app.py                 # FastAPI application
│   └── session_memory.py      # Session conversation tracking
├── config/
│   ├── config.yaml            # Central configuration
│   ├── response_templates.json
│   ├── settings.py            # Config loader
│   └── logging_setup.py       # Request tracing
├── data/
│   └── dataset.py             # 1523-sample dataset generator
├── evaluation/
│   └── evaluate.py            # Metrics & visualization
├── static/
│   └── index.html             # Browser UI
├── tests/
│   └── test_voicebot.py       # Pytest test suite
├── scripts/
│   ├── setup.sh               # Full setup script
│   ├── run_api.sh             # Start API server
│   ├── mic_client.py          # Microphone client
│   └── test_api.py            # API smoke tests
├── models/                    # Saved model weights (after training)
├── logs/                      # Application logs + session files
├── .env                       # API keys (not committed)
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🔧 Configuration

All settings in `config/config.yaml`. Key options:

```yaml
asr:
  model_name: "openai/whisper-base"  # fallback if no Groq key
  device: "cuda"

intent:
  model_dir: "models/intent_classifier"
  confidence_threshold: 0.15         # below this → smart fallback
  num_labels: 11

response:
  use_llm: false                      # true for LLM-based generation

tts:
  engine: "edge"                      # "gtts" for offline fallback
  edge_voice: "en-US-JennyNeural"
```

Environment variable overrides:
```bash
GROQ_API_KEY=your_key_here
VOICEBOT_ASR_DEVICE=cpu
VOICEBOT_TTS_ENGINE=gtts
```

---

## 🛠️ Troubleshooting

| Issue | Fix |
|-------|-----|
| `Intent model not found` | Run `python nlp/train_intent.py` first |
| `ffmpeg not recognized` | Install ffmpeg and add to PATH |
| `GROQ_API_KEY not set` | Create `.env` file with your key |
| `CUDA out of memory` | Set `device: cpu` in config.yaml |
| Edge TTS slow | Switch to `engine: gtts` in config.yaml |
| Low confidence | Lower `confidence_threshold` in config.yaml |

---

## 📋 Quick Reference

```bash
# First time setup
python data/dataset.py
python nlp/train_intent.py

# Start server
uvicorn api.app:app --host 0.0.0.0 --port 8000

# Open browser UI
open http://localhost:8000

# Run tests
pytest tests/ -v

# Generate evaluation plots
python evaluation/evaluate.py

# API documentation
open http://localhost:8000/docs
```
## Model Weights

The trained intent classifier model is not included in this repository due to size.

To generate the model:
1. Run `python data/dataset.py`
2. Run `python nlp/train_intent.py`

Training takes ~5-10 minutes on GPU and achieves 93% accuracy.


---

## 🚀 Future Improvements

- **Multilingual support:** Add translation layer between ASR and NLP for non-English queries
- **WebSocket streaming:** Real-time audio streaming for sub-2-second latency
- **Active learning:** Log low-confidence predictions for human labeling and periodic retraining
- **Conversation memory:** Persistent cross-session memory for returning customers
- **LLM integration:** Replace template mapping with fine-tuned LLM for dynamic responses
- **Speaker diarization:** Handle multi-speaker calls
- **Analytics dashboard:** Track intent distribution, confidence trends, session lengths

---

## 📄 License

MIT License — free to use, modify, and distribute.
