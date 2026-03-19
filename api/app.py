"""
VoiceBot FastAPI Application.
Exposes REST endpoints for ASR, Intent Classification, Response Generation,
TTS, and a unified /voicebot audio-to-audio endpoint.
Also serves the browser UI at GET /
"""
from dotenv import load_dotenv
load_dotenv()
import io
from contextlib import asynccontextmanager
import logging
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from asr.asr_module import ASRModule
from config.logging_setup import new_request_id, setup_logging
from config.settings import get_config
from nlp.intent_classifier import IntentClassifier
from response.response_generator import ResponseGenerator
from tts.tts_module import TTSModule
from api.session_memory import get_session_memory

# ── App init ─────────────────────────────────────────────────────────────────
cfg = get_config()
setup_logging(cfg["app"]["log_dir"], cfg["app"]["log_level"])
logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app):
    import asyncio
    logger.info("Pre-loading all models on startup...")
    loop = asyncio.get_event_loop()
    await loop.run_in_executor(None, get_asr)
    await loop.run_in_executor(None, get_intent)
    get_response_gen()
    get_tts()
    logger.info("All models loaded and ready!")
    yield

app = FastAPI(
    title="VoiceBot Customer Support API",
    description="End-to-end voice-based customer support automation system.",
    version=cfg["app"]["version"],
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Serve static files (UI)
STATIC_DIR = Path(__file__).parent.parent / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# ── UI Route ─────────────────────────────────────────────────────────────────
@app.get("/", include_in_schema=False)
def serve_ui():
    """Serve the browser UI."""
    ui_path = Path(__file__).parent.parent / "static" / "index.html"
    if not ui_path.exists():
        return {"message": "UI not found. Place index.html in static/"}
    return FileResponse(str(ui_path))


# ── Module singletons (lazy-loaded) ──────────────────────────────────────────
_asr: Optional[ASRModule] = None
_intent: Optional[IntentClassifier] = None
_response_gen: Optional[ResponseGenerator] = None
_tts: Optional[TTSModule] = None


def get_asr() -> ASRModule:
    global _asr
    if _asr is None:
        _asr = ASRModule(cfg["asr"])
    return _asr


def get_intent() -> IntentClassifier:
    global _intent
    if _intent is None:
        _intent = IntentClassifier(cfg["intent"])
    return _intent


def get_response_gen() -> ResponseGenerator:
    global _response_gen
    if _response_gen is None:
        _response_gen = ResponseGenerator(cfg["response"])
    return _response_gen


def get_tts() -> TTSModule:
    global _tts
    if _tts is None:
        _tts = TTSModule(cfg["tts"])
    return _tts

# Preload all models at startup — force actual model loading
# Preload all models at startup — force actual model loading
logger.info("Pre-loading all models...")
get_asr()._load_model()
get_intent()._load_model()
get_response_gen()
get_tts()
logger.info("All models ready!")

# Warm up TTS connection so first request is fast
logger.info("Warming up TTS connection...")
try:
    get_tts().synthesize("Hello, I am ready to assist you.")
    logger.info("TTS warmed up successfully!")
except Exception as e:
    logger.warning(f"TTS warmup failed: {e}")

# ── Pydantic models ───────────────────────────────────────────────────────────
class TranscribeResponse(BaseModel):
    request_id: str
    text: str
    duration_s: float
    latency_s: float
    language: str
    model: str


class IntentResponse(BaseModel):
    request_id: str
    intent: str
    confidence: float
    is_confident: bool
    all_scores: dict
    latency_ms: float


class GenerateResponseBody(BaseModel):
    intent: str = Field(..., description="Predicted intent label")
    confidence: float = Field(1.0, ge=0.0, le=1.0)
    original_text: Optional[str] = Field("", description="Original user query")


class GenerateResponseOut(BaseModel):
    request_id: str
    response: str
    intent: str
    source: str
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    version: str
    modules: dict


# ── Middleware: request ID ────────────────────────────────────────────────────
@app.middleware("http")
async def add_request_id(request, call_next):
    rid = new_request_id()
    response = await call_next(request)
    response.headers["X-Request-ID"] = rid
    return response


# ── Helper ────────────────────────────────────────────────────────────────────
async def save_upload(file: UploadFile) -> str:
    """Save uploaded audio to temp file. Auto-converts webm/ogg to wav."""
    import subprocess, tempfile
    suffix = Path(file.filename or "audio.wav").suffix.lower() or ".wav"
    contents = await file.read()
    max_bytes = cfg["api"]["max_audio_size_mb"] * 1024 * 1024
    if len(contents) > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio file exceeds {cfg['api']['max_audio_size_mb']}MB limit",
        )
    # Browser mic sends webm/ogg — convert to wav for Whisper
    if suffix in (".webm", ".ogg"):
        try:
            
            tmp_in = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
            tmp_in.write(contents)
            tmp_in.flush()
            tmp_in.close() 
            tmp_out_path = tmp_in.name + ".wav"
            subprocess.run([
                "ffmpeg", "-y", "-i", tmp_in.name,
                "-ar", "16000", "-ac", "1", tmp_out_path
            ], capture_output=True)
            with open(tmp_out_path, "rb") as f:
                contents = f.read()
            suffix = ".wav"
            Path(tmp_in.name).unlink(missing_ok=True)
            Path(tmp_out_path).unlink(missing_ok=True)
            logger.info("Converted browser audio to WAV via ffmpeg")
        except Exception as e:
            logger.warning(f"Audio conversion failed: {e}")

    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    tmp.write(contents)
    tmp.flush()
    return tmp.name

@app.on_event("startup")
async def preload_models():
    import asyncio
    loop = asyncio.get_event_loop()
    logger.info("Pre-loading all models on startup...")
    await loop.run_in_executor(None, get_asr)
    await loop.run_in_executor(None, get_intent)
    get_response_gen()
    get_tts()
    logger.info("✅ All models loaded and ready!")


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["System"])
def health_check():
    return {
        "status": "ok",
        "version": cfg["app"]["version"],
        "modules": {
            "asr": "ready" if _asr else "not_loaded",
            "intent": "ready" if _intent else "not_loaded",
            "response": "ready" if _response_gen else "not_loaded",
            "tts": "ready" if _tts else "not_loaded",
        },
    }


@app.post("/transcribe", response_model=TranscribeResponse, tags=["ASR"])
async def transcribe(file: UploadFile = File(..., description="WAV/MP3 audio file")):
    """Convert uploaded audio to text using Whisper ASR."""
    rid = new_request_id()
    tmp_path = None
    try:
        tmp_path = await save_upload(file)
        result = get_asr().transcribe(tmp_path)
        return TranscribeResponse(request_id=rid, **result)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink()


@app.post("/predict-intent", response_model=IntentResponse, tags=["NLP"])
async def predict_intent(text: str = Form(..., description="Text to classify")):
    """Classify intent from text."""
    rid = new_request_id()
    try:
        result = get_intent().predict(text)
        return IntentResponse(request_id=rid, **result)
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=f"Intent model not available: {e}")
    except Exception as e:
        logger.error(f"Intent prediction error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/generate-response", response_model=GenerateResponseOut, tags=["Response"])
async def generate_response(body: GenerateResponseBody):
    """Generate a customer support response for a given intent."""
    rid = new_request_id()
    try:
        result = get_response_gen().generate(
            intent=body.intent,
            confidence=body.confidence,
            original_text=body.original_text or "",
        )
        return GenerateResponseOut(request_id=rid, **result)
    except Exception as e:
        logger.error(f"Response generation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/synthesize", tags=["TTS"])
async def synthesize(text: str = Form(..., description="Text to convert to speech")):
    """Convert text to speech and return MP3 audio stream."""
    new_request_id()
    try:
        result = get_tts().synthesize(text)
        return StreamingResponse(
            io.BytesIO(result["audio_bytes"]),
            media_type="audio/mpeg",
            headers={
                "Content-Disposition": "attachment; filename=response.mp3",
                "X-TTS-Latency-Ms": str(result["latency_ms"]),
                "X-TTS-Engine": result["engine"],
            },
        )
    except Exception as e:
        logger.error(f"TTS synthesis error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/voicebot", tags=["Unified Pipeline"])
async def voicebot(
    file: UploadFile = File(..., description="Customer audio input"),
    session_id: Optional[str] = Form(None)
):
    """
    Unified voice bot endpoint: audio → audio.
    Pipeline: ASR → Intent Classification → Response Generation → TTS
    Returns MP3 audio + pipeline metadata in response headers.
    """
    rid = new_request_id()
    tmp_path = None
    overall_start = time.perf_counter()

    try:
        tmp_path = await save_upload(file)

        # Step 1: ASR
        logger.info(f"[{rid}] Step 1/4: ASR")
        logger.info(f"Audio file path: {tmp_path}")
        logger.info(f"File exists: {Path(tmp_path).exists()}")
        logger.info(f"File size: {Path(tmp_path).stat().st_size if Path(tmp_path).exists() else 'N/A'}")
        asr_result = get_asr().transcribe(tmp_path)
        if not asr_result or "text" not in asr_result:
            raise HTTPException(status_code=422, detail="Transcription failed — no text returned")
        transcript = asr_result["text"]

        if not transcript.strip():
            raise HTTPException(
                status_code=422,
                detail="Could not transcribe audio. Please ensure audio is clear.",
            )

        # Step 2: Intent
        # Step 2: Intent
        logger.info(f"[{rid}] Step 2/4: Intent")

        # Smart preprocessing — if user just said a number, treat as order ID
        import re
        session_history = get_session_memory().get_history(session_id) if session_id else []
        if re.match(r'^\d{3,}$', transcript.strip()) and session_history:
            prev_intent = session_history[-1]["intent"]
            if prev_intent == "cancel_order":
                transcript = f"My order ID is {transcript.strip()}"
            elif prev_intent == "request_refund":
                transcript = f"My order ID for refund is {transcript.strip()}"
            elif prev_intent == "order_status":
                transcript = f"Please check order {transcript.strip()}"
            logger.info(f"Order ID detected, enriched transcript: {transcript}")

        intent_result = get_intent().predict(transcript)
                # Step 3: Response
            
        logger.info(f"[{rid}] Step 3/4: Response")

        # Load session history for context
        session_id = get_session_memory().get_or_create(session_id)
        history = get_session_memory().get_history(session_id)
        context = get_session_memory().get_context_summary(session_id)

        response_result = get_response_gen().generate(
            intent=intent_result["intent"],
            confidence=intent_result["confidence"],
            original_text=transcript,
            context=context,
            history=history,
        )
        response_text = response_result["response"]

        # Save this turn to session memory
        get_session_memory().append(
            session_id=session_id,
            user_text=transcript,
            intent=intent_result["intent"],
            confidence=intent_result["confidence"],
            bot_response=response_text,
        )

        # Step 4: TTS
        logger.info(f"[{rid}] Step 4/4: TTS")
        tts_result = get_tts().synthesize(response_text)

        total_latency = time.perf_counter() - overall_start
        logger.info(f"[{rid}] Pipeline complete | intent={intent_result['intent']} | latency={total_latency:.2f}s")

        return StreamingResponse(
            io.BytesIO(tts_result["audio_bytes"]),
            media_type="audio/mpeg",
            headers={
                "X-Request-ID": rid,
                "X-Transcript": transcript[:200].encode('ascii', errors='replace').decode('ascii'),
                "X-Intent": intent_result["intent"],
                "X-Confidence": str(intent_result["confidence"]),
                "X-Total-Latency-S": str(round(total_latency, 3)),
                "X-Response-Text": response_text[:200].encode('ascii', errors='replace').decode('ascii'),
                "X-Session-ID": session_id,
                "Access-Control-Expose-Headers": "X-Transcript,X-Intent,X-Confidence,X-Total-Latency-S,X-Response-Text,X-Request-ID",
            },
        )

    except HTTPException:
        raise
    except FileNotFoundError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"[{rid}] Pipeline error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Pipeline error: {str(e)}")
    finally:
        if tmp_path and Path(tmp_path).exists():
            Path(tmp_path).unlink()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    api_cfg = cfg["api"]
    uvicorn.run(
        "api.app:app",
        host=api_cfg["host"],
        port=api_cfg["port"],
        reload=False,
        log_level=cfg["app"]["log_level"].lower(),
    )
