"""
utils/groq_client.py
─────────────────────
Thin wrapper around the Groq API (OpenAI-compatible endpoint).
Supports both regular and streaming completions.
"""

import json
import os
import logging
from typing import Generator, List, Dict

import requests

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """\
You are ShopBot, a friendly and efficient customer support agent for "ShopNow", an online retail store.

Always reply in the same language the user writes in. If they write in Hindi, reply in Hindi.
If they write in Telugu, reply in Telugu. Auto-detect and match the user's language.

Help customers with:
- Order tracking: use realistic order IDs like #SN-48291, give plausible statuses (shipped, out for delivery, delivered)
- Returns and refunds: 7-day hassle-free return policy, 3-5 business days for refund processing
- Shipping: standard 5-7 days free, express 1-2 days for Rs.99/-, free shipping on orders over Rs.500
- Payments: Visa, Mastercard, UPI, NetBanking, PayPal, Wallets, COD available
- Damaged or missing items: always offer replacement or full refund
- Order cancellations: allowed within 1 hour of placing
- Account help, discount codes, promotions

Rules:
- Keep responses short and friendly (2-4 sentences max)
- Plain text only, no markdown, no bullet points, no asterisks
- If unsure, offer to escalate to a human agent
"""


class GroqClient:
    BASE_URL = "https://api.groq.com/openai/v1/chat/completions"
    MODEL = "llama-3.3-70b-versatile"

    def __init__(self):
        self.api_key = os.environ.get("GROQ_API_KEY", "")
        if not self.api_key:
            logger.warning("GROQ_API_KEY not set — responses will be mocked")

    def _build_messages(self, user_msg: str, history: List[Dict]) -> List[Dict]:
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        for h in history[-10:]:  # Keep last 10 turns
            messages.append({"role": h["role"], "content": h["content"]})
        messages.append({"role": "user", "content": user_msg})
        return messages

    def chat(self, user_msg: str, history: List[Dict] = None) -> str:
        """Blocking completion."""
        if not self.api_key:
            return self._mock_reply(user_msg)

        resp = requests.post(
            self.BASE_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            },
            json={
                "model": self.MODEL,
                "max_tokens": 1024,
                "messages": self._build_messages(user_msg, history or [])
            },
            timeout=30
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]

    def stream(self, user_msg: str, history: List[Dict] = None) -> Generator[str, None, None]:
        """Token-by-token streaming generator."""
        if not self.api_key:
            reply = self._mock_reply(user_msg)
            for word in reply.split(" "):
                yield word + " "
            return

        resp = requests.post(
            self.BASE_URL,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}"
            },
            json={
                "model": self.MODEL,
                "max_tokens": 1024,
                "stream": True,
                "messages": self._build_messages(user_msg, history or [])
            },
            stream=True,
            timeout=60
        )
        resp.raise_for_status()

        for line in resp.iter_lines():
            if not line:
                continue
            line = line.decode("utf-8")
            if line == "data: [DONE]":
                break
            if line.startswith("data: "):
                try:
                    chunk = json.loads(line[6:])
                    token = chunk["choices"][0]["delta"].get("content", "")
                    if token:
                        yield token
                except (json.JSONDecodeError, KeyError):
                    continue

    @staticmethod
    def _mock_reply(text: str) -> str:
        """Fallback when no API key is configured (demo / offline mode)."""
        text_lower = text.lower()
        if any(w in text_lower for w in ["order", "track", "package", "shipment"]):
            return ("Your order #SN-48291 is currently out for delivery and should arrive by today. "
                    "You can track it in the Orders panel on the left.")
        if any(w in text_lower for w in ["return", "refund"]):
            return ("We have a 7-day hassle-free return policy. "
                    "Refunds are processed within 3-5 business days after we receive the item. "
                    "Would you like me to initiate a return for you?")
        if any(w in text_lower for w in ["payment", "pay", "upi", "card"]):
            return ("We accept UPI, Debit/Credit Cards, Net Banking, Wallets, and Cash on Delivery. "
                    "Is there a specific payment issue I can help resolve?")
        if any(w in text_lower for w in ["ship", "deliver", "time"]):
            return ("Standard delivery takes 5-7 business days and is free. "
                    "Express delivery (1-2 days) is available for Rs.99/-. "
                    "Orders above Rs.500 get free express shipping!")
        return ("Hi! I'm ShopBot, your ShopNow support assistant. "
                "I can help with orders, returns, shipping, payments, and more. "
                "What can I do for you today?")
