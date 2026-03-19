"""
WebSocket Real-Time Audio Streaming Module.

Handles:
- Chunked PCM audio received over WebSocket
- Streaming transcription using Whisper
- Full pipeline: audio chunks → text → intent → response → TTS audio
- Graceful handling of silence, noise, incomplete input
"""

import asyncio
import io
import logging
import time
import wave
from collections import deque
from typing import Optional

import numpy as np
from fastapi import WebSocket, WebSocketDisconnect

logger = logging.getLogger(__name__)

# Audio config — must match client
SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2  # 16-bit PCM
SILENCE_THRESHOLD = 0.01       # RMS below this = silence
SILENCE_DURATION_S = 1.5       # seconds of silence to trigger processing
MIN_SPEECH_DURATION_S = 0.5    # ignore clips shorter than this
MAX_BUFFER_DURATION_S = 15     # force-process if user speaks > 15s


class AudioBuffer:
    """Accumulates PCM chunks and detects speech/silence boundaries."""

    def __init__(self, sample_rate: int = SAMPLE_RATE):
        self.sample_rate = sample_rate
        self.chunks: deque = deque()
        self.total_samples = 0
        self.silence_samples = 0
        self.has_speech = False

    def add_chunk(self, pcm_bytes: bytes) -> None:
        arr = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
        self.chunks.append(arr)
        self.total_samples += len(arr)

        rms = float(np.sqrt(np.mean(arr ** 2))) if len(arr) > 0 else 0.0
        if rms > SILENCE_THRESHOLD:
            self.has_speech = True
            self.silence_samples = 0
        else:
            self.silence_samples += len(arr)

    @property
    def duration_s(self) -> float:
        return self.total_samples / self.sample_rate

    @property
    def silence_duration_s(self) -> float:
        return self.silence_samples / self.sample_rate

    def should_process(self) -> bool:
        """True if we have speech followed by enough silence, or buffer is full."""
        if not self.has_speech:
            return False
        if self.silence_duration_s >= SILENCE_DURATION_S:
            return True
        if self.duration_s >= MAX_BUFFER_DURATION_S:
            return True
        return False

    def to_wav_bytes(self) -> bytes:
        """Merge all chunks into a WAV byte string."""
        pcm = np.concatenate(list(self.chunks)) if self.chunks else np.array([], dtype=np.float32)
        pcm_int16 = (pcm * 32768).clip(-32768, 32767).astype(np.int16)

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(CHANNELS)
            wf.setsampwidth(SAMPLE_WIDTH)
            wf.setframerate(self.sample_rate)
            wf.writeframes(pcm_int16.tobytes())
        return buf.getvalue()

    def clear(self) -> None:
        self.chunks.clear()
        self.total_samples = 0
        self.silence_samples = 0
        self.has_speech = False


async def handle_realtime_stream(
    websocket: WebSocket,
    asr_module,
    intent_classifier,
    response_generator,
    tts_module,
) -> None:
    """
    WebSocket handler for real-time microphone streaming.

    Protocol (client → server):
        - Binary frames: raw 16-bit PCM audio at 16kHz mono
        - Text frame "END": signals end of session

    Protocol (server → client):
        - JSON text frames with status updates
        - Binary frame: MP3 audio response
    """
    await websocket.accept()
    logger.info("WebSocket connection established")

    buffer = AudioBuffer(sample_rate=SAMPLE_RATE)

    async def send_status(status: str, data: dict = None):
        import json
        payload = {"status": status, **(data or {})}
        await websocket.send_text(json.dumps(payload))

    try:
        await send_status("connected", {
            "message": "Ready. Stream 16kHz mono 16-bit PCM audio.",
            "sample_rate": SAMPLE_RATE,
            "silence_threshold_s": SILENCE_DURATION_S,
        })

        while True:
            # Receive next frame (binary PCM or text command)
            message = await asyncio.wait_for(websocket.receive(), timeout=30.0)

            # Text command
            if "text" in message:
                cmd = message["text"].strip().upper()
                if cmd == "END":
                    logger.info("Client sent END signal")
                    # Process whatever is left in buffer
                    if buffer.has_speech and buffer.duration_s >= MIN_SPEECH_DURATION_S:
                        await _process_buffer(
                            buffer, websocket, send_status,
                            asr_module, intent_classifier, response_generator, tts_module
                        )
                    await send_status("session_ended")
                    break
                elif cmd == "RESET":
                    buffer.clear()
                    await send_status("reset", {"message": "Buffer cleared."})
                continue

            # Binary PCM chunk
            if "bytes" in message:
                chunk = message["bytes"]
                if not chunk:
                    continue

                buffer.add_chunk(chunk)
                await send_status("buffering", {
                    "duration_s": round(buffer.duration_s, 2),
                    "has_speech": buffer.has_speech,
                    "silence_s": round(buffer.silence_duration_s, 2),
                })

                # Check if we should process
                if buffer.should_process():
                    if buffer.duration_s < MIN_SPEECH_DURATION_S:
                        await send_status("too_short", {"message": "Audio too short, listening..."})
                        buffer.clear()
                        continue

                    await _process_buffer(
                        buffer, websocket, send_status,
                        asr_module, intent_classifier, response_generator, tts_module
                    )
                    buffer.clear()
                    await send_status("listening", {"message": "Ready for next input."})

    except asyncio.TimeoutError:
        logger.warning("WebSocket timed out (30s inactivity)")
        await send_status("timeout", {"message": "Connection timed out due to inactivity."})

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected")

    except Exception as e:
        logger.error(f"WebSocket error: {e}", exc_info=True)
        try:
            await send_status("error", {"message": str(e)})
        except Exception:
            pass

    finally:
        logger.info("WebSocket session closed")


async def _process_buffer(
    buffer: AudioBuffer,
    websocket: WebSocket,
    send_status,
    asr_module,
    intent_classifier,
    response_generator,
    tts_module,
) -> None:
    """Run the full pipeline on the current audio buffer."""
    import json

    overall_start = time.perf_counter()
    await send_status("processing", {"message": "Processing your audio..."})

    # Step 1: ASR
    try:
        wav_bytes = buffer.to_wav_bytes()
        asr_result = await asyncio.get_event_loop().run_in_executor(
            None, asr_module.transcribe, wav_bytes
        )
        transcript = asr_result["text"].strip()
    except Exception as e:
        logger.error(f"ASR failed: {e}")
        await send_status("asr_error", {"message": "Could not transcribe audio. Please speak clearly."})
        return

    if not transcript:
        await send_status("no_speech", {"message": "No speech detected. Please try again."})
        return

    await send_status("transcribed", {
        "transcript": transcript,
        "asr_latency_s": asr_result["latency_s"],
    })

    # Step 2: Intent
    try:
        intent_result = await asyncio.get_event_loop().run_in_executor(
            None, intent_classifier.predict, transcript
        )
    except Exception as e:
        logger.error(f"Intent classification failed: {e}")
        await send_status("intent_error", {"message": "Could not classify intent."})
        return

    await send_status("intent_classified", {
        "intent": intent_result["intent"],
        "confidence": intent_result["confidence"],
        "is_confident": intent_result["is_confident"],
    })

    # Step 3: Response
    try:
        response_result = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: response_generator.generate(
                intent=intent_result["intent"],
                confidence=intent_result["confidence"],
                original_text=transcript,
            )
        )
        response_text = response_result["response"]
    except Exception as e:
        logger.error(f"Response generation failed: {e}")
        await send_status("response_error", {"message": "Could not generate response."})
        return

    await send_status("response_generated", {"response_text": response_text})

    # Step 4: TTS
    try:
        tts_result = await asyncio.get_event_loop().run_in_executor(
            None, lambda: tts_module.synthesize(response_text)
        )
        audio_bytes = tts_result["audio_bytes"]
    except Exception as e:
        logger.error(f"TTS failed: {e}")
        await send_status("tts_error", {"message": "Could not synthesize audio response."})
        return

    total_latency = time.perf_counter() - overall_start

    await send_status("audio_ready", {
        "total_latency_s": round(total_latency, 3),
        "audio_size_bytes": len(audio_bytes),
        "tts_latency_ms": tts_result["latency_ms"],
    })

    # Send MP3 audio as binary frame
    await websocket.send_bytes(audio_bytes)

    logger.info(
        f"WebSocket pipeline complete | "
        f"intent={intent_result['intent']} | "
        f"latency={total_latency:.2f}s"
    )
