"""
Microphone Input Router — two modes:

1. WebSocket /ws/voicebot
   True real-time streaming: client sends raw PCM chunks,
   server accumulates → runs pipeline → streams back MP3 + JSON metadata.

2. POST /mic/voicebot
   Record-then-submit: client records until silence detected,
   posts the full WAV blob, gets MP3 response back.
   Same pipeline as /voicebot but explicitly documents mic as source.
"""

import asyncio
import io
import logging
import struct
import time
import wave
from typing import Optional

import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.responses import StreamingResponse

logger = logging.getLogger(__name__)

router = APIRouter()

# ── Silence detection constants ───────────────────────────────────────────────
SILENCE_THRESHOLD = 0.01       # RMS amplitude below this = silence
SILENCE_DURATION_S = 1.5       # seconds of silence before auto-submit
SAMPLE_RATE = 16000
MIN_AUDIO_DURATION_S = 0.5     # ignore clips shorter than this


# ── Helpers ───────────────────────────────────────────────────────────────────

def pcm_bytes_to_numpy(pcm_bytes: bytes, sample_width: int = 2) -> np.ndarray:
    """Convert raw PCM bytes to float32 numpy array normalized to [-1, 1]."""
    fmt = f"{len(pcm_bytes) // sample_width}h"
    samples = struct.unpack(fmt, pcm_bytes)
    arr = np.array(samples, dtype=np.float32)
    max_val = float(2 ** (8 * sample_width - 1))
    return arr / max_val


def numpy_to_wav_bytes(audio: np.ndarray, sample_rate: int = SAMPLE_RATE) -> bytes:
    """Convert float32 numpy array to WAV bytes."""
    pcm = (audio * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def is_silent(audio_chunk: np.ndarray) -> bool:
    """Check if an audio chunk is silent based on RMS energy."""
    rms = float(np.sqrt(np.mean(audio_chunk ** 2)))
    return rms < SILENCE_THRESHOLD


def run_pipeline(wav_bytes: bytes, get_asr, get_intent, get_response_gen, get_tts) -> dict:
    """Run the full ASR → Intent → Response → TTS pipeline on WAV bytes."""
    # ASR
    asr_result = get_asr().transcribe(wav_bytes)
    transcript = asr_result["text"].strip()

    if not transcript:
        return {
            "error": "Could not transcribe audio. Please speak clearly and try again.",
            "transcript": "",
            "intent": None,
            "response_text": None,
            "audio_bytes": None,
        }

    # Intent
    intent_result = get_intent().predict(transcript)

    # Response
    response_result = get_response_gen().generate(
        intent=intent_result["intent"],
        confidence=intent_result["confidence"],
        original_text=transcript,
    )
    response_text = response_result["response"]

    # TTS
    tts_result = get_tts().synthesize(response_text)

    return {
        "error": None,
        "transcript": transcript,
        "intent": intent_result["intent"],
        "confidence": intent_result["confidence"],
        "response_text": response_text,
        "audio_bytes": tts_result["audio_bytes"],
    }


# ── 1. WebSocket endpoint — true real-time streaming ─────────────────────────

@router.websocket("/ws/voicebot")
async def websocket_voicebot(websocket: WebSocket):
    """
    Real-time microphone streaming via WebSocket.

    Protocol:
      Client → Server:
        - Send raw PCM chunks (16kHz, 16-bit, mono) as binary frames
        - Send text frame "END" to signal end of speech

      Server → Client:
        - JSON frame with transcript + intent + response text
        - Binary frame with MP3 audio bytes
        - JSON frame {"status": "ready"} when ready for next input

    Example JS client:
        const ws = new WebSocket("ws://localhost:8000/ws/voicebot");
        ws.binaryType = "arraybuffer";

        // Send PCM chunks from MediaRecorder
        mediaRecorder.ondataavailable = (e) => ws.send(e.data);

        // Signal end
        ws.send("END");

        ws.onmessage = (e) => {
            if (typeof e.data === "string") {
                const meta = JSON.parse(e.data);
                console.log(meta.transcript, meta.intent);
            } else {
                // MP3 audio bytes
                const blob = new Blob([e.data], { type: "audio/mpeg" });
                const audio = new Audio(URL.createObjectURL(blob));
                audio.play();
            }
        };
    """
    await websocket.accept()
    logger.info("WebSocket connection opened")

    # Import module getters from main app
    from api.app import get_asr, get_intent, get_response_gen, get_tts

    audio_buffer = bytearray()
    silence_frames = 0
    frames_per_chunk = SAMPLE_RATE // 10  # 100ms chunks
    silence_frame_threshold = int(SILENCE_DURATION_S * 10)  # frames of silence

    try:
        while True:
            try:
                message = await asyncio.wait_for(websocket.receive(), timeout=30.0)
            except asyncio.TimeoutError:
                await websocket.send_json({"error": "Connection timed out due to inactivity"})
                break

            # Text control message
            if "text" in message:
                text = message["text"]

                if text == "END":
                    # Client explicitly signals end of speech
                    if len(audio_buffer) < SAMPLE_RATE * 2 * MIN_AUDIO_DURATION_S:
                        await websocket.send_json({"error": "Audio too short. Please speak for at least 0.5 seconds."})
                        audio_buffer.clear()
                        await websocket.send_json({"status": "ready"})
                        continue

                    await _process_and_respond(
                        websocket, bytes(audio_buffer),
                        get_asr, get_intent, get_response_gen, get_tts
                    )
                    audio_buffer.clear()
                    silence_frames = 0
                    await websocket.send_json({"status": "ready"})

                elif text == "PING":
                    await websocket.send_json({"status": "pong"})

            # Binary audio chunk
            elif "bytes" in message:
                chunk_bytes = message["bytes"]
                if not chunk_bytes:
                    continue

                audio_buffer.extend(chunk_bytes)

                # Auto-detect silence for auto-submit
                chunk_arr = pcm_bytes_to_numpy(chunk_bytes)
                if is_silent(chunk_arr):
                    silence_frames += 1
                else:
                    silence_frames = 0

                # Auto-submit if sustained silence detected
                if (silence_frames >= silence_frame_threshold and
                        len(audio_buffer) >= SAMPLE_RATE * 2 * MIN_AUDIO_DURATION_S):

                    logger.info(f"Auto-submit triggered after {SILENCE_DURATION_S}s silence")
                    await websocket.send_json({"status": "processing"})

                    await _process_and_respond(
                        websocket, bytes(audio_buffer),
                        get_asr, get_intent, get_response_gen, get_tts
                    )
                    audio_buffer.clear()
                    silence_frames = 0
                    await websocket.send_json({"status": "ready"})

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")
    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await websocket.send_json({"error": f"Server error: {str(e)}"})
        except Exception:
            pass
    finally:
        logger.info("WebSocket connection closed")


async def _process_and_respond(websocket, pcm_bytes, get_asr, get_intent, get_response_gen, get_tts):
    """Run pipeline and send results back over WebSocket."""
    start = time.perf_counter()

    try:
        # Convert PCM → WAV bytes
        audio_arr = pcm_bytes_to_numpy(pcm_bytes)
        wav_bytes = numpy_to_wav_bytes(audio_arr)

        # Run pipeline in thread pool (blocking I/O)
        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            run_pipeline,
            wav_bytes, get_asr, get_intent, get_response_gen, get_tts
        )

        total_latency = time.perf_counter() - start

        if result["error"]:
            await websocket.send_json({"error": result["error"]})
            return

        # Send metadata as JSON first
        await websocket.send_json({
            "transcript": result["transcript"],
            "intent": result["intent"],
            "confidence": result["confidence"],
            "response_text": result["response_text"],
            "latency_s": round(total_latency, 3),
        })

        # Send MP3 audio as binary
        await websocket.send_bytes(result["audio_bytes"])

    except Exception as e:
        logger.error(f"Pipeline error in WebSocket handler: {e}", exc_info=True)
        await websocket.send_json({"error": f"Pipeline failed: {str(e)}"})


# ── 2. HTTP POST endpoint — record then submit ────────────────────────────────

@router.post("/mic/voicebot", tags=["Microphone"])
async def mic_voicebot(
    file: UploadFile = File(..., description="Recorded mic audio (WAV/MP3). Client records until silence, then POSTs.")
):
    """
    Record-then-submit microphone endpoint.

    The client records audio from the microphone (stopping on silence or
    button release), then POSTs the full audio file here.

    Identical pipeline to /voicebot but:
    - Explicitly documents microphone as the expected source
    - Returns the same MP3 stream + metadata headers
    - Suitable for clients that don't support WebSockets

    Typical client flow:
        1. User presses "Record" button
        2. Browser captures mic audio via MediaRecorder API
        3. On silence / button release → stop recording
        4. POST the blob to this endpoint
        5. Play returned MP3 automatically (user gesture = the record button click)
    """
    from api.app import get_asr, get_intent, get_response_gen, get_tts, save_upload
    from config.logging_setup import new_request_id

    rid = new_request_id()
    tmp_path = None

    try:
        tmp_path = await save_upload(file)

        loop = asyncio.get_event_loop()
        result = await loop.run_in_executor(
            None,
            run_pipeline,
            open(tmp_path, "rb").read(),
            get_asr, get_intent, get_response_gen, get_tts
        )

        if result["error"]:
            raise HTTPException(status_code=422, detail=result["error"])

        return StreamingResponse(
            io.BytesIO(result["audio_bytes"]),
            media_type="audio/mpeg",
            headers={
                "X-Request-ID": rid,
                "X-Source": "microphone",
                "X-Transcript": result["transcript"][:200],
                "X-Intent": result["intent"],
                "X-Confidence": str(result["confidence"]),
                "X-Response-Text": result["response_text"][:200],
            },
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"[{rid}] mic/voicebot error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        import os
        if tmp_path:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass
