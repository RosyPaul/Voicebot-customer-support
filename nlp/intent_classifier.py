"""
Intent Classification Module.
Runs inference on trained DistilBERT intent classifier.
"""

import json
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

logger = logging.getLogger(__name__)


class IntentClassifier:
    """
    Loads fine-tuned DistilBERT model and performs intent classification
    with confidence scores.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.model_dir = config.get("model_dir", "models/intent_classifier")
        self.max_length = config.get("max_length", 128)
        self.confidence_threshold = config.get("confidence_threshold", 0.5)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if torch.cuda.is_available():
            torch.cuda.set_device(0)

        self._model = None
        self._tokenizer = None
        self._label_map = None

        logger.info(f"IntentClassifier initialized | model_dir={self.model_dir} | device={self.device}")

    def _load_model(self):
        """Lazy-load model and tokenizer."""
        if self._model is not None:
            return

        model_path = Path(self.model_dir)
        if not model_path.exists():
            raise FileNotFoundError(
                f"Intent model not found at {model_path}. "
                "Run nlp/train_intent.py first."
            )

        logger.info(f"Loading intent classifier from {model_path}...")
        self._tokenizer = AutoTokenizer.from_pretrained(str(model_path))
        self._model = AutoModelForSequenceClassification.from_pretrained(str(model_path))
        self._model.to(self.device)
        self._model.eval()

        # Load label map
        label_file = model_path / "config.json"
        import json
        with open(label_file) as f:
            model_config = json.load(f)
        self._id2label = model_config.get("id2label", {})
        self._label2id = model_config.get("label2id", {})

        logger.info(f"Intent model loaded | labels={len(self._id2label)}")

    def predict(self, text: str) -> Dict:
        """
        Classify intent of input text.

        Returns:
            dict with intent, confidence, all_scores, is_confident
        """
        self._load_model()
        start = time.perf_counter()

        if not text or not text.strip():
            return self._fallback_result("Empty input text")

        encoding = self._tokenizer(
            text.strip(),
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )

        input_ids = encoding["input_ids"].to(self.device)
        attention_mask = encoding["attention_mask"].to(self.device)

        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            probs = F.softmax(logits, dim=-1)[0]

        pred_idx = probs.argmax().item()
        confidence = probs[pred_idx].item()
        intent = self._id2label.get(str(pred_idx), "unknown")

        all_scores = {
            self._id2label.get(str(i), f"label_{i}"): round(probs[i].item(), 4)
            for i in range(len(probs))
        }

        latency = time.perf_counter() - start
        is_confident = confidence >= self.confidence_threshold

        logger.info(
            f"Intent predicted | intent={intent} | confidence={confidence:.4f} | "
            f"is_confident={is_confident} | latency={latency*1000:.1f}ms"
        )

        return {
            "intent": intent,
            "confidence": round(confidence, 4),
            "is_confident": is_confident,
            "all_scores": all_scores,
            "latency_ms": round(latency * 1000, 2),
        }

    def predict_batch(self, texts: List[str]) -> List[Dict]:
        """Classify a batch of texts."""
        return [self.predict(t) for t in texts]

    def _fallback_result(self, reason: str) -> Dict:
        return {
            "intent": "fallback",
            "confidence": 0.0,
            "is_confident": False,
            "all_scores": {},
            "latency_ms": 0.0,
            "reason": reason,
        }
