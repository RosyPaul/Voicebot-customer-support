"""
Text-to-Speech (TTS) Module.
Supports Edge TTS (default), gTTS, and Coqui TTS.
"""

import asyncio
import io
import logging
import time
from pathlib import Path
from typing import Dict, Optional

logger = logging.getLogger(__name__)


class TTSModule:
    def __init__(self, config: Dict):
        self.config = config
        self.engine = config.get("engine", "edge").lower()
        self.language = config.get("language", "en")
        self.slow = config.get("slow", False)
        self.output_dir = Path(config.get("output_dir", "logs/audio_outputs"))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.edge_voice = config.get("edge_voice", "en-US-JennyNeural")
        self._coqui_tts = None
        logger.info(f"TTSModule initialized | engine={self.engine}")

    def synthesize(self, text: str, output_path: Optional[str] = None) -> Dict:
        if not text or not text.strip():
            raise ValueError("Cannot synthesize empty text")
        if len(text) > 1000:
            text = text[:997] + "..."

        start = time.perf_counter()

        if self.engine == "edge":
            audio_bytes = self._synthesize_edge(text)
        elif self.engine == "gtts":
            audio_bytes = self._synthesize_gtts(text)
        elif self.engine == "coqui":
            audio_bytes = self._synthesize_coqui(text)
        else:
            raise ValueError(f"Unsupported engine: {self.engine}")

        latency = time.perf_counter() - start

        import uuid
        saved_path = output_path or str(
            self.output_dir / f"tts_{uuid.uuid4().hex[:8]}.mp3"
        )
        with open(saved_path, "wb") as f:
            f.write(audio_bytes)

        logger.info(
            f"TTS synthesized | engine={self.engine} | "
            f"latency={latency*1000:.1f}ms"
        )

        return {
            "audio_bytes": audio_bytes,
            "output_path": saved_path,
            "audio_size_bytes": len(audio_bytes),
            "latency_ms": round(latency * 1000, 2),
            "engine": self.engine,
        }

    def _synthesize_edge(self, text: str) -> bytes:
        """Synthesize using Microsoft Edge TTS neural voices."""
        try:
            import edge_tts
        except ImportError:
            raise ImportError("Install edge-tts: pip install edge-tts")

        def run_in_thread():
            import asyncio
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                async def _run():
                    communicate = edge_tts.Communicate(text, self.edge_voice)
                    audio_chunks = []
                    async for chunk in communicate.stream():
                        if chunk["type"] == "audio":
                            audio_chunks.append(chunk["data"])
                    return b"".join(audio_chunks)
                return loop.run_until_complete(_run())
            finally:
                loop.close()

        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_in_thread)
            return future.result(timeout=30)

    def _synthesize_gtts(self, text: str) -> bytes:
        from gtts import gTTS
        tts = gTTS(text=text, lang=self.language, slow=self.slow)
        buffer = io.BytesIO()
        tts.write_to_fp(buffer)
        return buffer.getvalue()

    def _synthesize_coqui(self, text: str) -> bytes:
        self._load_coqui()
        import tempfile
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            self._coqui_tts.tts_to_file(text=text, file_path=tmp_path)
            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            Path(tmp_path).unlink(missing_ok=True)

    def _load_coqui(self):
        if self._coqui_tts is not None:
            return
        from TTS.api import TTS
        model_name = self.config.get("coqui", {}).get(
            "model_name", "tts_models/en/ljspeech/tacotron2-DDC"
        )
        self._coqui_tts = TTS(model_name=model_name, progress_bar=False)

    def get_supported_engines(self):
        return ["edge", "gtts", "coqui"]