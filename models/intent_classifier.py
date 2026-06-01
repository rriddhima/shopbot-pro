"""
models/intent_classifier.py
─────────────────────────────
TF-IDF + Multinomial Naive Bayes intent classifier.

Trained on a hand-crafted dataset of e-commerce customer support queries.
This module demonstrates classical NLP / text classification pipeline —
a core ML concept covered in the curriculum.

Intents
───────
  order_status      – "Where is my order?", "Track my package"
  return_refund     – "How do I return?", "I want a refund"
  shipping_info     – "Shipping time", "Do you ship internationally?"
  payment_issue     – "Payment failed", "Which cards do you accept?"
  damaged_item      – "Item arrived broken", "Wrong product received"
  cancel_order      – "Cancel my order", "Stop the order"
  discount_promo    – "Discount code", "Any offers today?"
  account_help      – "Reset password", "Update my address"
  human_agent       – "Talk to a person", "Connect me to support"
  general           – Anything else
"""

import re
import logging
from typing import Dict, List, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Training Data
# ──────────────────────────────────────────────
TRAINING_DATA: List[Tuple[str, str]] = [
    # order_status
    ("where is my order", "order_status"),
    ("track my package", "order_status"),
    ("what is the status of my order", "order_status"),
    ("my order hasn't arrived yet", "order_status"),
    ("when will my order be delivered", "order_status"),
    ("order tracking", "order_status"),
    ("track shipment", "order_status"),
    ("delivery update", "order_status"),
    ("has my order shipped", "order_status"),
    ("order not received", "order_status"),
    ("expected delivery date", "order_status"),
    ("out for delivery", "order_status"),
    ("where is my package", "order_status"),
    ("shipment status", "order_status"),

    # return_refund
    ("how do i return an item", "return_refund"),
    ("i want to return this product", "return_refund"),
    ("refund request", "return_refund"),
    ("i need a refund", "return_refund"),
    ("return policy", "return_refund"),
    ("how long does refund take", "return_refund"),
    ("can i exchange this product", "return_refund"),
    ("initiate a return", "return_refund"),
    ("product return process", "return_refund"),
    ("money back guarantee", "return_refund"),
    ("7 day return", "return_refund"),
    ("refund not received", "return_refund"),

    # shipping_info
    ("how long does shipping take", "shipping_info"),
    ("do you offer express shipping", "shipping_info"),
    ("shipping cost", "shipping_info"),
    ("free shipping", "shipping_info"),
    ("do you ship internationally", "shipping_info"),
    ("shipping to india", "shipping_info"),
    ("delivery time", "shipping_info"),
    ("standard shipping", "shipping_info"),
    ("overnight delivery", "shipping_info"),
    ("what are the shipping options", "shipping_info"),

    # payment_issue
    ("payment failed", "payment_issue"),
    ("my payment didn't go through", "payment_issue"),
    ("which payment methods do you accept", "payment_issue"),
    ("can i pay with upi", "payment_issue"),
    ("credit card not working", "payment_issue"),
    ("cod available", "payment_issue"),
    ("cash on delivery", "payment_issue"),
    ("pay with paypal", "payment_issue"),
    ("payment declined", "payment_issue"),
    ("billing issue", "payment_issue"),

    # damaged_item
    ("i received a damaged item", "damaged_item"),
    ("item arrived broken", "damaged_item"),
    ("wrong product received", "damaged_item"),
    ("product is defective", "damaged_item"),
    ("item is damaged", "damaged_item"),
    ("got the wrong item", "damaged_item"),
    ("product quality issue", "damaged_item"),
    ("missing item in package", "damaged_item"),
    ("box was damaged", "damaged_item"),

    # cancel_order
    ("cancel my order", "cancel_order"),
    ("i want to cancel", "cancel_order"),
    ("stop my order", "cancel_order"),
    ("order cancellation", "cancel_order"),
    ("can i cancel after placing", "cancel_order"),
    ("how to cancel order", "cancel_order"),
    ("cancel before shipping", "cancel_order"),

    # discount_promo
    ("do you have any discount codes", "discount_promo"),
    ("promo code", "discount_promo"),
    ("coupon code", "discount_promo"),
    ("any offers", "discount_promo"),
    ("sale today", "discount_promo"),
    ("first order discount", "discount_promo"),
    ("loyalty points", "discount_promo"),
    ("referral code", "discount_promo"),

    # account_help
    ("reset my password", "account_help"),
    ("update my address", "account_help"),
    ("change email", "account_help"),
    ("login problem", "account_help"),
    ("account locked", "account_help"),
    ("delete my account", "account_help"),
    ("manage my profile", "account_help"),
    ("forgot password", "account_help"),

    # human_agent
    ("talk to a human", "human_agent"),
    ("connect me to support agent", "human_agent"),
    ("speak to someone", "human_agent"),
    ("i want to talk to a person", "human_agent"),
    ("real agent please", "human_agent"),
    ("escalate my issue", "human_agent"),
    ("contact support", "human_agent"),

    # general
    ("hello", "general"),
    ("hi there", "general"),
    ("good morning", "general"),
    ("thanks", "general"),
    ("thank you", "general"),
    ("okay", "general"),
    ("bye", "general"),
    ("what products do you sell", "general"),
    ("help me", "general"),
    ("what can you do", "general"),
]


# ──────────────────────────────────────────────
# Classifier
# ──────────────────────────────────────────────
class IntentClassifier:
    """
    Text classification pipeline:
      1. Preprocessing (lowercase, punctuation removal)
      2. TF-IDF Vectorisation (unigrams + bigrams)
      3. Multinomial Naive Bayes classifier
    """

    INTENT_LABELS = {
        "order_status": "📦 Order Status",
        "return_refund": "↩️ Return / Refund",
        "shipping_info": "🚚 Shipping Info",
        "payment_issue": "💳 Payment Issue",
        "damaged_item": "⚠️ Damaged Item",
        "cancel_order": "❌ Cancel Order",
        "discount_promo": "🎁 Discount / Promo",
        "account_help": "👤 Account Help",
        "human_agent": "🧑 Human Agent",
        "general": "💬 General",
    }

    def __init__(self):
        self.pipeline: Pipeline | None = None
        self.label_encoder = LabelEncoder()
        self._train()

    # ── Preprocessing ──
    @staticmethod
    def _preprocess(text: str) -> str:
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", " ", text)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    # ── Training ──
    def _train(self):
        texts, labels = zip(*TRAINING_DATA)
        texts = [self._preprocess(t) for t in texts]
        encoded_labels = self.label_encoder.fit_transform(labels)

        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=(1, 2),
                max_features=5000,
                sublinear_tf=True
            )),
            ("clf", MultinomialNB(alpha=0.5))
        ])
        self.pipeline.fit(texts, encoded_labels)
        logger.info("IntentClassifier trained on %d samples, %d classes",
                    len(texts), len(self.label_encoder.classes_))

    # ── Inference ──
    def predict(self, text: str) -> str:
        processed = self._preprocess(text)
        encoded = self.pipeline.predict([processed])[0]
        return self.label_encoder.inverse_transform([encoded])[0]

    def confidence(self, text: str) -> float:
        processed = self._preprocess(text)
        proba = self.pipeline.predict_proba([processed])[0]
        return float(np.max(proba))

    def all_scores(self, text: str) -> Dict[str, float]:
        processed = self._preprocess(text)
        proba = self.pipeline.predict_proba([processed])[0]
        classes = self.label_encoder.classes_
        return {cls: round(float(p), 4) for cls, p in sorted(
            zip(classes, proba), key=lambda x: -x[1]
        )}

    def friendly_label(self, intent: str) -> str:
        return self.INTENT_LABELS.get(intent, intent)
