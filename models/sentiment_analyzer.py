"""
models/sentiment_analyzer.py
──────────────────────────────
Rule-based lexicon sentiment analyser tailored for customer support text.

Approach:
  - Positive / negative word lexicon (domain-specific expansions)
  - Negation handling ("not happy" → negative)
  - Intensity modifiers ("very angry" → strong negative)
  - Outputs: positive | neutral | negative + a [-1, 1] compound score

This demonstrates rule-based NLP, a classic technique contrasted with
the ML-based intent classifier in the same project.
"""

import re
import logging
from typing import Tuple

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# Lexicons
# ──────────────────────────────────────────────
POSITIVE_WORDS = {
    "great", "good", "excellent", "awesome", "amazing", "fantastic",
    "wonderful", "happy", "satisfied", "pleased", "love", "liked",
    "perfect", "best", "helpful", "quick", "fast", "easy", "nice",
    "brilliant", "superb", "thanks", "thank", "appreciate", "delighted",
    "smooth", "impressed", "received", "arrived", "delivered", "resolved",
    "working", "works", "fine", "okay", "ok"
}

NEGATIVE_WORDS = {
    "bad", "terrible", "horrible", "awful", "broken", "damaged",
    "wrong", "missing", "late", "delayed", "never", "not", "failed",
    "failure", "disappointed", "angry", "upset", "frustrated", "annoyed",
    "problem", "issue", "error", "stuck", "stolen", "lost", "worst",
    "useless", "scam", "fraud", "refund", "cancel", "return", "complaint",
    "defective", "fake", "poor", "waste", "expensive", "overcharged"
}

INTENSIFIERS = {
    "very": 1.3, "extremely": 1.5, "really": 1.2, "so": 1.2,
    "absolutely": 1.4, "totally": 1.3, "completely": 1.3, "super": 1.25
}

NEGATION_WORDS = {"not", "no", "never", "cannot", "can't", "don't",
                  "didn't", "won't", "hasn't", "haven't", "isn't", "wasn't"}


# ──────────────────────────────────────────────
# Analyser
# ──────────────────────────────────────────────
class SentimentAnalyzer:
    """
    Lexicon-based sentiment analyser with negation and intensity handling.
    Returns label: 'positive' | 'neutral' | 'negative'
    and a compound score in [-1.0, 1.0].
    """

    def _tokenize(self, text: str) -> list:
        return re.findall(r"\b\w+\b", text.lower())

    def analyze(self, text: str) -> Tuple[str, float]:
        tokens = self._tokenize(text)
        score = 0.0
        n = len(tokens)

        for i, token in enumerate(tokens):
            # Look back 2 words for negation
            window = tokens[max(0, i - 2): i]
            negated = any(w in NEGATION_WORDS for w in window)

            # Intensity multiplier from preceding word
            intensity = 1.0
            if i > 0 and tokens[i - 1] in INTENSIFIERS:
                intensity = INTENSIFIERS[tokens[i - 1]]

            if token in POSITIVE_WORDS:
                delta = intensity
                score += -delta if negated else delta
            elif token in NEGATIVE_WORDS:
                delta = intensity
                score += delta if negated else -delta

        # Normalise to [-1, 1]
        compound = max(-1.0, min(1.0, score / max(n, 1) * 4))

        if compound > 0.1:
            label = "positive"
        elif compound < -0.1:
            label = "negative"
        else:
            label = "neutral"

        return label, round(compound, 4)

    def predict(self, text: str) -> str:
        label, _ = self.analyze(text)
        return label

    def score(self, text: str) -> float:
        _, compound = self.analyze(text)
        return compound

    def emoji(self, text: str) -> str:
        label = self.predict(text)
        return {"positive": "😊", "neutral": "😐", "negative": "😟"}.get(label, "😐")
