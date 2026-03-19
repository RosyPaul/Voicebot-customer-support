"""
Unit & integration tests for VoiceBot modules.
Run: pytest tests/ -v
"""

import io
import json
import struct
import sys
import wave
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent))


# ────────────────────────────────────────────────────────────────
# Fixtures
# ────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_config():
    from config.settings import load_config
    return load_config()


@pytest.fixture
def mock_wav_bytes():
    """Generate a silent 1-second WAV file in memory."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    return buf.getvalue()


@pytest.fixture
def mock_wav_file(tmp_path, mock_wav_bytes):
    path = tmp_path / "test_audio.wav"
    path.write_bytes(mock_wav_bytes)
    return str(path)


# ────────────────────────────────────────────────────────────────
# Config Tests
# ────────────────────────────────────────────────────────────────

class TestConfig:
    def test_config_loads(self, sample_config):
        assert "asr" in sample_config
        assert "intent" in sample_config
        assert "tts" in sample_config
        assert "api" in sample_config

    def test_required_keys(self, sample_config):
        assert "model_name" in sample_config["asr"]
        assert "model_dir" in sample_config["intent"]
        assert "engine" in sample_config["tts"]


# ────────────────────────────────────────────────────────────────
# ASR Tests
# ────────────────────────────────────────────────────────────────

class TestASRModule:
    def test_load_audio_bytes(self, mock_wav_bytes):
        from asr.asr_module import ASRModule
        asr = ASRModule({"model_name": "openai/whisper-small", "device": "cpu"})
        audio, sr = asr._load_audio(mock_wav_bytes)
        assert isinstance(audio, np.ndarray)
        assert sr == 16000
        assert len(audio) > 0

    def test_load_audio_file(self, mock_wav_file):
        from asr.asr_module import ASRModule
        asr = ASRModule({"model_name": "openai/whisper-small", "device": "cpu"})
        audio, sr = asr._load_audio(mock_wav_file)
        assert sr == 16000
        assert len(audio) > 0

    def test_unsupported_format_raises(self, tmp_path):
        from asr.asr_module import ASRModule
        bad_file = tmp_path / "audio.xyz"
        bad_file.write_bytes(b"fake")
        asr = ASRModule({"model_name": "openai/whisper-small", "device": "cpu"})
        with pytest.raises(ValueError, match="Unsupported format"):
            asr._load_audio(str(bad_file))

    def test_transcribe_mocked(self, mock_wav_file):
        from asr.asr_module import ASRModule
        asr = ASRModule({"model_name": "openai/whisper-small", "device": "cpu", "chunk_length_s": 30})
        mock_pipeline = MagicMock(return_value={"text": "  where is my order  "})
        asr._pipeline = mock_pipeline

        result = asr.transcribe(mock_wav_file)
        assert result["text"] == "where is my order"
        assert "latency_s" in result
        assert "duration_s" in result


# ────────────────────────────────────────────────────────────────
# Intent Classifier Tests
# ────────────────────────────────────────────────────────────────

class TestIntentClassifier:
    def test_fallback_on_empty(self, sample_config):
        from nlp.intent_classifier import IntentClassifier

        clf = IntentClassifier(sample_config["intent"])
        clf._model = MagicMock()
        clf._tokenizer = MagicMock()

        result = clf._fallback_result("empty")
        assert result["intent"] == "fallback"
        assert result["confidence"] == 0.0
        assert not result["is_confident"]

    def test_predict_structure(self, sample_config):
        """Test predict output structure with a mocked model."""
        import torch
        from nlp.intent_classifier import IntentClassifier

        clf = IntentClassifier(sample_config["intent"])

        # Mock tokenizer
        mock_enc = {
            "input_ids": torch.zeros((1, 128), dtype=torch.long),
            "attention_mask": torch.ones((1, 128), dtype=torch.long),
        }
        clf._tokenizer = MagicMock(return_value=mock_enc)
        clf._id2label = {str(i): f"label_{i}" for i in range(10)}
        clf._label2id = {v: int(k) for k, v in clf._id2label.items()}

        # Mock model output
        logits = torch.zeros(1, 10)
        logits[0, 3] = 5.0  # label_3 most confident
        mock_output = MagicMock()
        mock_output.logits = logits
        clf._model = MagicMock(return_value=mock_output)

        result = clf.predict("where is my order?")
        assert "intent" in result
        assert "confidence" in result
        assert "is_confident" in result
        assert "all_scores" in result
        assert result["intent"] == "label_3"
        assert result["confidence"] > 0.9


# ────────────────────────────────────────────────────────────────
# Response Generator Tests
# ────────────────────────────────────────────────────────────────

class TestResponseGenerator:
    def test_template_response(self, sample_config):
        from response.response_generator import ResponseGenerator
        gen = ResponseGenerator(sample_config["response"])
        result = gen.generate("order_status", 0.95)
        assert "response" in result
        assert len(result["response"]) > 10
        assert result["source"] == "template"

    def test_fallback_on_low_confidence(self, sample_config):
        from response.response_generator import ResponseGenerator
        gen = ResponseGenerator(sample_config["response"])
        result = gen.generate("order_status", 0.1)
        assert result["source"] == "fallback"

    def test_fallback_intent(self, sample_config):
        from response.response_generator import ResponseGenerator
        gen = ResponseGenerator(sample_config["response"])
        result = gen.generate("fallback", 0.9)
        assert result["source"] == "fallback"

    def test_all_intents_have_responses(self, sample_config):
        from response.response_generator import ResponseGenerator
        intents = sample_config["intent"]["labels"]
        gen = ResponseGenerator(sample_config["response"])
        for intent in intents:
            result = gen.generate(intent, 0.9)
            assert result["response"], f"Empty response for intent: {intent}"


# ────────────────────────────────────────────────────────────────
# TTS Tests
# ────────────────────────────────────────────────────────────────

class TestTTSModule:
    def test_gtts_synthesize(self, tmp_path, sample_config):
        from tts.tts_module import TTSModule
        cfg = {**sample_config["tts"], "output_dir": str(tmp_path)}
        tts = TTSModule(cfg)

        with patch("gtts.gTTS") as MockGTTS:
            mock_instance = MagicMock()
            mock_instance.write_to_fp = lambda fp: fp.write(b"fake_mp3_bytes")
            MockGTTS.return_value = mock_instance

            result = tts.synthesize("Hello, how can I help you?")

        assert "audio_bytes" in result
        assert result["audio_size_bytes"] > 0
        assert result["engine"] == "gtts"

    def test_empty_text_raises(self, tmp_path, sample_config):
        from tts.tts_module import TTSModule
        cfg = {**sample_config["tts"], "output_dir": str(tmp_path)}
        tts = TTSModule(cfg)
        with pytest.raises(ValueError, match="empty"):
            tts.synthesize("")


# ────────────────────────────────────────────────────────────────
# Dataset Tests
# ────────────────────────────────────────────────────────────────

class TestDataset:
    def test_dataset_generation(self, tmp_path):
        from data.dataset import generate_dataset, INTENTS
        train, val, test = generate_dataset(output_dir=str(tmp_path))
        assert len(train) > 0
        assert len(val) > 0
        assert len(test) > 0
        assert "text" in train.columns
        assert "intent" in train.columns
        assert "label" in train.columns
        assert len(INTENTS) == 10

    def test_label_map_created(self, tmp_path):
        from data.dataset import generate_dataset
        generate_dataset(output_dir=str(tmp_path))
        label_map = json.loads((tmp_path / "label_map.json").read_text())
        assert "label2id" in label_map
        assert "id2label" in label_map
        assert len(label_map["label2id"]) == 10


# ────────────────────────────────────────────────────────────────
# API Integration Tests (using TestClient)
# ────────────────────────────────────────────────────────────────

class TestAPIEndpoints:
    @pytest.fixture
    def client(self):
        from fastapi.testclient import TestClient
        from api.app import app
        return TestClient(app)

    def test_health_endpoint(self, client):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_generate_response_endpoint(self, client):
        resp = client.post(
            "/generate-response",
            json={"intent": "order_status", "confidence": 0.95, "original_text": "where is my order"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "response" in data
        assert len(data["response"]) > 5

    def test_generate_response_fallback(self, client):
        resp = client.post(
            "/generate-response",
            json={"intent": "order_status", "confidence": 0.1}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["source"] == "fallback"
