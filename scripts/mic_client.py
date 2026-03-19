"""
Microphone Client for VoiceBot API.

Records audio from the user's microphone and sends it to the
/voicebot REST endpoint. Plays back the audio response automatically.

Usage:
    python scripts/mic_client.py                  # default 5s recording
    python scripts/mic_client.py --duration 8     # custom duration
    python scripts/mic_client.py --auto-silence   # stop on silence

Requirements:
    pip install sounddevice soundfile playsound numpy requests
"""

import argparse
import io
import sys
import time
import tempfile
from pathlib import Path

import numpy as np
import requests
import sounddevice as sd
import soundfile as sf

API_BASE = "http://localhost:8000"
SAMPLE_RATE = 16000
CHANNELS = 1
SILENCE_THRESHOLD = 0.01   # RMS below this = silence
SILENCE_DURATION_S = 1.5   # stop after this many seconds of silence


def record_fixed(duration_s: int = 5) -> np.ndarray:
    """Record a fixed-duration audio clip from the microphone."""
    print(f"\n🎙️  Recording for {duration_s} seconds... Speak now!")
    audio = sd.rec(
        int(duration_s * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="int16",
    )
    sd.wait()
    print("✅  Recording complete.\n")
    return audio


def record_until_silence(max_duration_s: int = 30) -> np.ndarray:
    """
    Record from microphone and stop automatically after silence is detected.
    Captures in 100ms chunks and monitors RMS energy.
    """
    print("\n🎙️  Recording... Speak now! (stops automatically on silence)")
    print("   Press Ctrl+C to stop manually.\n")

    chunk_size = int(SAMPLE_RATE * 0.1)   # 100ms chunks
    all_chunks = []
    silent_chunks = 0
    required_silent_chunks = int(SILENCE_DURATION_S / 0.1)
    max_chunks = int(max_duration_s / 0.1)
    recording_started = False

    try:
        with sd.InputStream(samplerate=SAMPLE_RATE, channels=CHANNELS, dtype="int16") as stream:
            for _ in range(max_chunks):
                chunk, _ = stream.read(chunk_size)
                all_chunks.append(chunk.copy())

                rms = float(np.sqrt(np.mean(chunk.astype(np.float32) ** 2))) / 32768.0

                if rms > SILENCE_THRESHOLD:
                    recording_started = True
                    silent_chunks = 0
                    sys.stdout.write("█")
                    sys.stdout.flush()
                elif recording_started:
                    silent_chunks += 1
                    sys.stdout.write("░")
                    sys.stdout.flush()
                    if silent_chunks >= required_silent_chunks:
                        print("\n✅  Silence detected, stopping.\n")
                        break
    except KeyboardInterrupt:
        print("\n✅  Recording stopped manually.\n")

    if not all_chunks:
        raise RuntimeError("No audio recorded.")

    return np.concatenate(all_chunks, axis=0)


def audio_to_wav_bytes(audio: np.ndarray) -> bytes:
    """Convert numpy audio array to WAV bytes."""
    buf = io.BytesIO()
    sf.write(buf, audio, SAMPLE_RATE, format="WAV", subtype="PCM_16")
    buf.seek(0)
    return buf.getvalue()


def send_to_voicebot(wav_bytes: bytes) -> dict:
    """POST audio to /voicebot and return response info."""
    print("📡  Sending to VoiceBot API...")
    start = time.perf_counter()

    try:
        resp = requests.post(
            f"{API_BASE}/voicebot",
            files={"file": ("mic_recording.wav", wav_bytes, "audio/wav")},
            timeout=30,
        )
    except requests.ConnectionError:
        print(f"❌  Could not connect to API at {API_BASE}")
        print("    Make sure the server is running: bash scripts/run_api.sh")
        sys.exit(1)

    latency = time.perf_counter() - start

    if resp.status_code != 200:
        print(f"❌  API error {resp.status_code}: {resp.text}")
        sys.exit(1)

    headers = resp.headers
    return {
        "audio_bytes": resp.content,
        "transcript": headers.get("X-Transcript", "N/A"),
        "intent": headers.get("X-Intent", "N/A"),
        "confidence": headers.get("X-Confidence", "N/A"),
        "response_text": headers.get("X-Response-Text", "N/A"),
        "pipeline_latency_s": headers.get("X-Total-Latency-S", "N/A"),
        "client_latency_s": round(latency, 3),
    }


def play_audio(audio_bytes: bytes) -> None:
    """Save MP3 to temp file and play it."""
    try:
        from playsound import playsound
    except ImportError:
        print("⚠️  playsound not installed. Saving to mic_response.mp3 instead.")
        Path("mic_response.mp3").write_bytes(audio_bytes)
        return

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = tmp.name

    try:
        print("🔊  Playing response...\n")
        playsound(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)


def print_results(result: dict) -> None:
    print("=" * 55)
    print("  VOICEBOT RESPONSE")
    print("=" * 55)
    print(f"  🎤 You said    : {result['transcript']}")
    print(f"  🧠 Intent      : {result['intent']}")
    print(f"  📊 Confidence  : {result['confidence']}")
    print(f"  💬 Response    : {result['response_text']}")
    print(f"  ⚡ API latency : {result['pipeline_latency_s']}s")
    print(f"  🌐 RTT latency : {result['client_latency_s']}s")
    print("=" * 55 + "\n")


def main():
    parser = argparse.ArgumentParser(description="VoiceBot Microphone Client")
    parser.add_argument("--duration", type=int, default=5,
                        help="Recording duration in seconds (default: 5)")
    parser.add_argument("--auto-silence", action="store_true",
                        help="Stop recording automatically on silence")
    parser.add_argument("--api", type=str, default=API_BASE,
                        help=f"API base URL (default: {API_BASE})")
    parser.add_argument("--no-play", action="store_true",
                        help="Don't play audio response, save to file instead")
    args = parser.parse_args()

    global API_BASE
    API_BASE = args.api

    print("\n🤖 VoiceBot Microphone Client")
    print(f"   API: {API_BASE}\n")

    # Step 1: Record from mic
    if args.auto_silence:
        audio = record_until_silence()
    else:
        audio = record_fixed(args.duration)

    # Step 2: Convert to WAV bytes
    wav_bytes = audio_to_wav_bytes(audio)
    duration = len(audio) / SAMPLE_RATE
    print(f"   Captured {duration:.1f}s of audio ({len(wav_bytes):,} bytes)")

    # Step 3: Send to API
    result = send_to_voicebot(wav_bytes)

    # Step 4: Print pipeline results
    print_results(result)

    # Step 5: Play or save response audio
    if not args.no_play:
        play_audio(result["audio_bytes"])
    else:
        out = Path("mic_response.mp3")
        out.write_bytes(result["audio_bytes"])
        print(f"   Response saved: {out}")


if __name__ == "__main__":
    main()
