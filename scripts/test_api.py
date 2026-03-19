"""
API usage examples — run after starting the server.
Run: python scripts/test_api.py
"""

import io
import struct
import wave
import requests

BASE_URL = "http://localhost:8000"


def make_silent_wav(duration_s=1, sample_rate=16000) -> bytes:
    """Create a silent WAV file in memory for testing."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"\x00\x00" * sample_rate * duration_s)
    return buf.getvalue()


def test_health():
    print("\n=== /health ===")
    resp = requests.get(f"{BASE_URL}/health")
    print(resp.json())


def test_predict_intent():
    print("\n=== /predict-intent ===")
    queries = [
        "Where is my order?",
        "I want to cancel my subscription",
        "I forgot my password",
        "The app keeps crashing",
        "I need a refund",
    ]
    for q in queries:
        resp = requests.post(f"{BASE_URL}/predict-intent", data={"text": q})
        d = resp.json()
        print(f"  '{q}' → {d['intent']} ({d['confidence']:.2f})")


def test_generate_response():
    print("\n=== /generate-response ===")
    payload = {
        "intent": "order_status",
        "confidence": 0.95,
        "original_text": "Where is my package?"
    }
    resp = requests.post(f"{BASE_URL}/generate-response", json=payload)
    d = resp.json()
    print(f"  Intent: {d['intent']}")
    print(f"  Response: {d['response']}")


def test_synthesize():
    print("\n=== /synthesize ===")
    resp = requests.post(
        f"{BASE_URL}/synthesize",
        data={"text": "Hello! Your order is being processed and will arrive soon."}
    )
    if resp.status_code == 200:
        with open("test_output.mp3", "wb") as f:
            f.write(resp.content)
        print(f"  Audio saved to test_output.mp3 ({len(resp.content)} bytes)")
    else:
        print(f"  Error: {resp.text}")


def test_transcribe():
    print("\n=== /transcribe ===")
    wav_bytes = make_silent_wav()
    resp = requests.post(
        f"{BASE_URL}/transcribe",
        files={"file": ("test.wav", wav_bytes, "audio/wav")}
    )
    d = resp.json()
    print(f"  Transcript: '{d.get('text', '')}'")
    print(f"  Duration: {d.get('duration_s')}s | Latency: {d.get('latency_s')}s")


def test_voicebot_pipeline():
    print("\n=== /voicebot (unified) ===")
    wav_bytes = make_silent_wav()
    resp = requests.post(
        f"{BASE_URL}/voicebot",
        files={"file": ("test.wav", wav_bytes, "audio/wav")}
    )
    if resp.status_code == 200:
        with open("voicebot_response.mp3", "wb") as f:
            f.write(resp.content)
        headers = resp.headers
        print(f"  Transcript : {headers.get('X-Transcript', 'N/A')}")
        print(f"  Intent     : {headers.get('X-Intent', 'N/A')}")
        print(f"  Confidence : {headers.get('X-Confidence', 'N/A')}")
        print(f"  Latency    : {headers.get('X-Total-Latency-S', 'N/A')}s")
        print(f"  Response   : {headers.get('X-Response-Text', 'N/A')}")
        print(f"  Audio saved: voicebot_response.mp3")
    else:
        print(f"  Error {resp.status_code}: {resp.text}")


if __name__ == "__main__":
    test_health()
    test_predict_intent()
    test_generate_response()
    test_synthesize()
    test_transcribe()
    test_voicebot_pipeline()
