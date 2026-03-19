"""
Response Generation Module.
Generates context-aware customer support responses using intent + session history.
"""

import json
import logging
import re
import time
from pathlib import Path
from typing import Dict, List, Optional

logger = logging.getLogger(__name__)

# Vague follow-up phrases that need context to understand
VAGUE_PHRASES = [
    "i don't need it", "i dont need it",
    "i just don't like it", "i just dont like it",
    "not anymore", "never mind", "nevermind",
    "forget it", "i changed my mind",
    "i no longer want it", "i no longer need it",
    "cancel it", "stop it", "end it",
    "i don't want it anymore", "i dont want it",
    "its too expensive", "it's too expensive",
    "too costly", "can't afford it", "cant afford it",
]

# Positive closing phrases
GRATITUDE_PHRASES = [
    "thank you", "thanks", "thank u", "thx",
    "appreciated", "great help", "helpful",
    "perfect", "wonderful", "awesome",
    "you're amazing", "youre amazing",
]


class ResponseGenerator:
    """
    Generates customer support responses.
    Uses session history to provide context-aware replies.
    """

    def __init__(self, config: Dict):
        self.config = config
        self.use_llm = config.get("use_llm", False)
        self.max_response_length = config.get("max_response_length", 200)
        templates_file = config.get("templates_file", "config/response_templates.json")
        self._templates = self._load_templates(templates_file)
        self._llm_pipeline = None
        logger.info(f"ResponseGenerator initialized | use_llm={self.use_llm}")

    def _load_templates(self, templates_file: str) -> Dict:
        path = Path(templates_file)
        if not path.exists():
            logger.warning(f"Templates file not found: {path}")
            return {"fallback": {"default": "I'm sorry, I couldn't understand. Please try again."}}
        with open(path) as f:
            templates = json.load(f)
        logger.info(f"Loaded {len(templates)} response templates")
        return templates

    def generate(
        self,
        intent: str,
        confidence: float,
        original_text: str = "",
        context: str = "",
        history: Optional[List[Dict]] = None,
    ) -> Dict:
        """
        Generate a context-aware response for the predicted intent.
        """
        start = time.perf_counter()
        history = history or []
        text_lower = original_text.lower().strip()

        # ── Special case: gratitude/thank you ────────────────────────────
        if self._is_gratitude(text_lower):
            response = "You're very welcome! I'm glad I could help. Is there anything else I can assist you with today?"
            return self._build_result(response, "gratitude", start)

        # ── Special case: order ID provided ──────────────────────────────
        if self._contains_order_id(original_text):
            order_response = self._handle_order_id(original_text, history)
            if order_response:
                return self._build_result(order_response, "order_id_followup", start)

        # ── Special case: vague follow-up ────────────────────────────────
        if self._is_vague_followup(text_lower) and history:
            vague_response = self._handle_vague_followup(text_lower, history)
            if vague_response:
                return self._build_result(vague_response, "vague_followup", start)

        # ── Low confidence → smart fallback ──────────────────────────────
        if confidence < 0.4 or intent == "fallback":
            response = self._get_smart_fallback(text_lower, history)
            return self._build_result(response, "fallback", start)

        # ── Normal template response ──────────────────────────────────────
        response = self._get_contextual_response(intent, original_text, history)
        return self._build_result(response, "template", start)

    def _get_contextual_response(
        self,
        intent: str,
        original_text: str,
        history: List[Dict],
    ) -> str:
        """Get context-aware template response."""
        base_response = self._get_template_response(intent)
        prev_intent = history[-1]["intent"] if history else None
        turn_count = len(history)

        # Greeting after previous conversation — don't repeat full greeting
        if intent == "general_greeting" and turn_count > 0:
            return "Of course! I'm still here to help. What can I assist you with?"

        # Same intent repeated — use follow-up template
        if prev_intent == intent and turn_count > 1:
            follow_up = self._templates.get(intent, {}).get("follow_up")
            if follow_up:
                return follow_up

        # Add human escalation only after 5+ turns of same issue
        if turn_count >= 5 and prev_intent == intent:
            return (
                base_response +
                " If you'd like, I can also connect you with a human agent for immediate assistance."
            )

        return base_response

    def _handle_order_id(self, text: str, history: List[Dict]) -> Optional[str]:
        """Handle when user provides an order ID."""
        order_id = self._extract_order_id(text)
        if not order_id or not history:
            return None

        prev_intent = history[-1]["intent"]

        if prev_intent == "cancel_order":
            return (
                f"Thank you! I'm processing the cancellation for order {order_id} right away. "
                f"You will receive a confirmation email within 2 business hours. "
                f"Is there anything else I can help you with?"
            )
        elif prev_intent == "order_status":
            return (
                f"I'm checking the status of order {order_id} for you. "
                f"Your order is currently being processed and is expected to arrive within 3-5 business days. "
                f"You'll receive a tracking number via email once it ships."
            )
        elif prev_intent == "request_refund":
            return (
                f"Thank you for providing order {order_id}. "
                f"I've initiated the refund process for this order. "
                f"Refunds typically take 5-7 business days to appear in your account."
            )
        else:
            return (
                f"Thank you for providing order ID {order_id}. "
                f"I've noted that down. Could you please let me know what you need help with regarding this order?"
            )

    def _handle_vague_followup(self, text_lower: str, history: List[Dict]) -> Optional[str]:
        """Handle vague follow-up phrases using previous context."""
        prev_intent = history[-1]["intent"] if history else None

        if not prev_intent:
            return None

        if prev_intent == "cancel_order":
            return (
                "No problem at all! I'll process the cancellation for your order right away. "
                "Could you please provide your order ID so I can complete this for you?"
            )
        elif prev_intent == "subscription_cancel":
            if any(p in text_lower for p in ["expensive", "costly", "afford", "price", "high"]):
                return (
                    "I understand the pricing is a concern. "
                    "Before cancelling, would you be interested in a discounted plan? "
                    "We have options that might work better for your budget. "
                    "If you'd still like to cancel, I'll process that right away."
                )
            return (
                "I understand. I'll go ahead and process your subscription cancellation. "
                "You'll continue to have access until the end of your current billing period. "
                "Is there anything else I can help you with?"
            )
        elif prev_intent == "request_refund":
            return (
                "Understood! I'll initiate the refund process for you. "
                "Could you please provide your order ID so I can process this?"
            )
        elif prev_intent == "technical_support":
            return (
                "I'm sorry to hear you're still having issues. "
                "Let me escalate this to our technical team for immediate assistance. "
                "Could you describe the problem in more detail?"
            )

        return None

    def _get_smart_fallback(self, text_lower: str, history: List[Dict]) -> str:
        """Return a smart fallback based on context."""
        prev_intent = history[-1]["intent"] if history else None

        # If we have previous context suggest related options
        if prev_intent == "cancel_order":
            return (
                "I want to make sure I help you correctly. "
                "Are you looking to cancel your order? "
                "If so, please provide your order ID and I'll take care of it."
            )
        elif prev_intent == "order_status":
            return (
                "Could you please provide your order ID? "
                "I'll look up the status right away."
            )
        elif prev_intent == "billing_inquiry":
            return (
                "I'd be happy to help with your billing question. "
                "Could you please clarify what you need — invoice, payment method, charges, or something else?"
            )
        elif prev_intent == "technical_support":
            return (
                "I want to help resolve your technical issue. "
                "Could you describe what's happening in more detail?"
            )

        # Generic fallback
        return (
            "I'm sorry, I didn't quite catch that. "
            "I can help you with orders, refunds, billing, subscriptions, or technical support. "
            "What do you need help with today?"
        )

    def _is_gratitude(self, text_lower: str) -> bool:
        """Check if text expresses gratitude."""
        return any(phrase in text_lower for phrase in GRATITUDE_PHRASES)

    def _is_vague_followup(self, text_lower: str) -> bool:
        """Check if text is a vague follow-up needing context."""
        return any(phrase in text_lower for phrase in VAGUE_PHRASES)

    def _contains_order_id(self, text: str) -> bool:
        """Check if text contains a numeric order ID (4+ digits)."""
        return bool(re.search(r'\b\d{3,}\b', text))

    def _extract_order_id(self, text: str) -> Optional[str]:
        """Extract numeric order ID from text."""
        match = re.search(r'\b(\d{3,})\b', text)
        return match.group(1) if match else None

    def _get_template_response(self, intent: str) -> str:
        """Get default template response for an intent."""
        intent_templates = self._templates.get(intent)
        if not intent_templates:
            return self._templates.get("fallback", {}).get(
                "default",
                "Thank you for contacting us. How can I help you today?"
            )
        return intent_templates.get("default", "")

    def _build_result(self, response: str, source: str, start: float) -> Dict:
        """Build standard response dict."""
        latency = time.perf_counter() - start
        logger.info(
            f"Response generated | source={source} | latency={latency*1000:.1f}ms"
        )
        return {
            "response": response,
            "intent": source,
            "source": source,
            "latency_ms": round(latency * 1000, 2),
        }

    def _generate_with_llm(self, intent: str, original_text: str, context: str) -> str:
        """Optional LLM-based generation with context."""
        self._load_llm()
        base = self._get_template_response(intent)
        context_str = f"Previous conversation:\n{context}\n\n" if context else ""
        prompt = (
            f"You are a helpful customer support agent. "
            f"{context_str}"
            f"The customer said: '{original_text}'. "
            f"Their intent is: {intent}. "
            f"Provide a helpful, professional response in 2-3 sentences. "
            f"Base your response on: {base}"
        )
        try:
            result = self._llm_pipeline(
                prompt,
                max_new_tokens=150,
                do_sample=False,
                pad_token_id=self._llm_pipeline.tokenizer.eos_token_id,
            )
            generated = result[0]["generated_text"][len(prompt):].strip()
            return generated if len(generated) > 20 else base
        except Exception as e:
            logger.warning(f"LLM generation failed: {e}")
            return base

    def _load_llm(self):
        if self._llm_pipeline is not None:
            return
        from transformers import pipeline
        import torch
        self._llm_pipeline = pipeline(
            "text-generation",
            model="facebook/opt-350m",
            device=0 if torch.cuda.is_available() else -1,
        )