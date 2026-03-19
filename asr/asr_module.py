"""
ASR Module - Automatic Speech Recognition.

Primary: Groq API (Whisper large - fast, free, accurate)
Fallback: Local OpenAI Whisper (if no API key)

Handles:
- Audio loading and validation
- Noise-resilient transcription
- WER evaluation
"""

import io
import logging
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".wav", ".mp3", ".flac", ".m4a", ".ogg", ".webm"}


class ASRModule:
    """
    Speech-to-text using Groq API (Whisper large) with local Whisper fallback.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.model_name = config.get("model_name", "openai/whisper-base")
        self.device = config.get("device", "cuda" if torch.cuda.is_available() else "cpu")
        self.language = config.get("language", "en")
        self.chunk_length_s = config.get("chunk_length_s", 30)
        self._pipeline = None
        self._groq_client = None

        # Load API key from environment
        self._groq_api_key = os.getenv("GROQ_API_KEY")
        self._use_groq = bool(self._groq_api_key)

        if self._use_groq:
            logger.info("ASRModule initialized | engine=Groq (whisper-large-v3)")
        else:
            logger.info(f"ASRModule initialized | engine=local Whisper | model={self.model_name}")

    def _load_groq_client(self):
        """Initialize Groq client."""
        if self._groq_client is not None:
            return
        try:
            from groq import Groq
            self._groq_client = Groq(api_key=self._groq_api_key)
            logger.info("Groq client initialized successfully")
        except ImportError:
            raise ImportError("Install groq: pip install groq")

    def _load_model(self):
        """Load local Whisper model as fallback."""
        if self._use_groq:
            self._load_groq_client()
            return

        if self._pipeline is not None:
            return

        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline

        logger.info("Loading local Whisper ASR model...")

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.float16 if torch.cuda.is_available() else torch.float32

        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            self.model_name,
            torch_dtype=torch_dtype,
            low_cpu_mem_usage=True,
            use_safetensors=True,
        )
        model.to(device)

        if torch.cuda.is_available():
            logger.info(f"GPU memory after loading: {torch.cuda.memory_allocated(0)/1024**2:.1f}MB")

        processor = AutoProcessor.from_pretrained(self.model_name)

        self._pipeline = pipeline(
            "automatic-speech-recognition",
            model=model,
            tokenizer=processor.tokenizer,
            feature_extractor=processor.feature_extractor,
            torch_dtype=torch_dtype,
            device=device,
            chunk_length_s=self.chunk_length_s,
            stride_length_s=3,
        )
        logger.info(f"Local Whisper loaded on {device} | dtype={torch_dtype}")

    def transcribe(self, audio_input) -> Dict:
        self._load_model()
        start = time.perf_counter()

        if self._use_groq:
            # Send file directly to Groq — no local processing needed
            transcript = self._transcribe_groq(audio_input)
            duration_s = 0.0
        else:
            try:
                audio_array, sample_rate = self._load_audio(audio_input)
            except Exception as e:
                logger.error(f"Audio loading failed: {e}")
                raise ValueError(f"Could not process audio input: {e}") from e
            duration_s = len(audio_array) / sample_rate
            logger.info(f"Transcribing audio | duration={duration_s:.2f}s")
            transcript = self._transcribe_local(audio_array, sample_rate)
        latency = time.perf_counter() - start
        logger.info(f"Transcription complete | text='{transcript[:80]}' | latency={latency:.2f}s")
        return {
            "text": transcript,
            "duration_s": round(duration_s, 3),
            "latency_s": round(latency, 3),
            "language": self.language,
            "model": "groq/whisper-large-v3" if self._use_groq else self.model_name,
        }

    def _transcribe_groq(self, audio_input) -> str:
        """Transcribe using Groq API."""
        try:
            # Get raw bytes from input
            if isinstance(audio_input, (str, Path)):
                with open(audio_input, "rb") as f:
                    audio_bytes = f.read()
                filename = Path(audio_input).name
            elif isinstance(audio_input, bytes):
                audio_bytes = audio_input
                filename = "audio.wav"
            elif isinstance(audio_input, np.ndarray):
                audio_bytes = self._numpy_to_wav(audio_input)
                filename = "audio.wav"
            else:
                raise TypeError(f"Unsupported input type: {type(audio_input)}")

            if not audio_bytes:
                raise ValueError("Empty audio bytes received")

            logger.info(f"Sending to Groq | size={len(audio_bytes)} bytes")

            response = self._groq_client.audio.transcriptions.create(
                file=(filename, audio_bytes),
                model="whisper-large-v3",
                language=self.language,
                response_format="json",
            )

            if hasattr(response, 'text'):
                return response.text.strip()
            elif isinstance(response, dict):
                return response.get('text', '').strip()
            elif isinstance(response, str):
                return response.strip()
            else:
                raise ValueError(f"Unexpected response type: {type(response)}")

        except Exception as e:
            logger.error(f"Groq transcription failed: {e}")
            raise RuntimeError(f"Groq transcription failed: {e}") from e

    def _transcribe_local(self, audio_array: np.ndarray, sample_rate: int) -> str:
        """Transcribe using local Whisper model."""
        try:
            result = self._pipeline(
                {"array": audio_array, "sampling_rate": sample_rate},
                generate_kwargs={"language": self.language, "task": "transcribe"},
                return_timestamps=False,
            )
            return result["text"].strip()
        except Exception as e:
            logger.error(f"Local Whisper inference failed: {e}")
            raise RuntimeError(f"Transcription failed: {e}") from e

    def _numpy_to_wav(self, audio_array: np.ndarray, sample_rate: int = 16000) -> bytes:
        """Convert numpy array to WAV bytes."""
        import wave
        buf = io.BytesIO()
        audio_int16 = (audio_array * 32767).astype(np.int16)
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sample_rate)
            wf.writeframes(audio_int16.tobytes())
        return buf.getvalue()

    def _load_audio(self, audio_input) -> Tuple[np.ndarray, int]:
        """Load audio into float32 numpy array at 16kHz."""
        import librosa

        target_sr = 16000

        if isinstance(audio_input, (str, Path)):
            path = Path(audio_input)
            if not path.exists():
                raise FileNotFoundError(f"Audio file not found: {path}")
            if path.suffix.lower() not in SUPPORTED_FORMATS:
                raise ValueError(
                    f"Unsupported format: {path.suffix}. Supported: {SUPPORTED_FORMATS}"
                )
            audio_array, sr = librosa.load(str(path), sr=target_sr, mono=True)

        elif isinstance(audio_input, bytes):
            audio_array, sr = librosa.load(
                io.BytesIO(audio_input), sr=target_sr, mono=True
            )

        elif isinstance(audio_input, np.ndarray):
            audio_array = audio_input.astype(np.float32)
            sr = target_sr

        else:
            raise TypeError(f"Unsupported audio input type: {type(audio_input)}")

        max_val = np.abs(audio_array).max()
        if max_val > 0:
            audio_array = audio_array / max_val

        return audio_array, sr

    def evaluate_wer(self, test_samples: List[Dict]) -> Dict:
        """Compute Word Error Rate on audio/reference pairs."""
        try:
            from jiwer import wer, compute_measures
        except ImportError:
            raise ImportError("Install jiwer: pip install jiwer")

        hypotheses, references = [], []

        for sample in test_samples:
            try:
                result = self.transcribe(sample["audio_path"])
                hypotheses.append(result["text"].lower())
                references.append(sample["reference"].lower())
            except Exception as e:
                logger.warning(f"Skipping sample {sample.get('audio_path')}: {e}")

        if not hypotheses:
            return {"wer": None, "error": "No valid samples to evaluate"}

        measures = compute_measures(references, hypotheses)
        wer_score = wer(references, hypotheses)

        logger.info(f"WER Evaluation | samples={len(hypotheses)} | WER={wer_score:.4f}")

        return {
            "wer": round(wer_score, 4),
            "substitutions": measures["substitutions"],
            "deletions": measures["deletions"],
            "insertions": measures["insertions"],
            "sample_count": len(hypotheses),
        }
