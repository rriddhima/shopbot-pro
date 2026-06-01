"""
utils/analytics.py
───────────────────
Lightweight analytics engine.
Tracks events, conversations, CSAT scores, and computes dashboard stats.
"""

import json
import os
from datetime import datetime
from typing import Dict, List, Optional

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
os.makedirs(DATA_DIR, exist_ok=True)
EVENTS_FILE = os.path.join(DATA_DIR, "events.json")
CONVOS_FILE = os.path.join(DATA_DIR, "conversations.json")


class AnalyticsEngine:
    # ── Events ──
    def track_event(self, session_id: str, event_type: str, data: Dict = None):
        events = self._load(EVENTS_FILE, [])
        events.append({
            "session_id": session_id,
            "type": event_type,
            "data": data or {},
            "timestamp": datetime.now().isoformat()
        })
        self._save(EVENTS_FILE, events)

    def get_events(self) -> List[Dict]:
        return self._load(EVENTS_FILE, [])

    # ── Conversations ──
    def save_message(self, session_id: str, role: str, content: str,
                     intent: str = None, sentiment: str = None):
        convos = self._load(CONVOS_FILE, {})
        if session_id not in convos:
            convos[session_id] = {
                "id": session_id,
                "messages": [],
                "started_at": datetime.now().isoformat(),
                "rated": False,
                "score": None,
            }
        convos[session_id]["messages"].append({
            "role": role,
            "content": content,
            "intent": intent,
            "sentiment": sentiment,
            "time": datetime.now().isoformat()
        })
        self._save(CONVOS_FILE, convos)

    def get_all_conversations(self) -> List[Dict]:
        return list(self._load(CONVOS_FILE, {}).values())

    def mark_rated(self, session_id: str, score: int):
        convos = self._load(CONVOS_FILE, {})
        if session_id in convos:
            convos[session_id]["rated"] = True
            convos[session_id]["score"] = score
            self._save(CONVOS_FILE, convos)

    # ── Dashboard Stats ──
    def get_dashboard_stats(self) -> Dict:
        events = self.get_events()
        convos = self._load(CONVOS_FILE, {})

        sessions = {e["session_id"] for e in events if e["type"] == "session_start"}
        messages_sent = sum(1 for e in events if e["type"] == "message_sent")
        tickets = sum(1 for e in events if e["type"] == "ticket_created")

        csat_scores = [
            c["score"] for c in convos.values()
            if c.get("rated") and c.get("score") is not None
        ]
        avg_csat = round(sum(csat_scores) / len(csat_scores), 1) if csat_scores else None

        # Intent distribution from message events
        intent_counts: Dict[str, int] = {}
        for e in events:
            if e["type"] == "message_sent":
                intent = e.get("data", {}).get("intent", "general")
                intent_counts[intent] = intent_counts.get(intent, 0) + 1

        # Sentiment distribution
        sentiment_counts: Dict[str, int] = {}
        for e in events:
            if e["type"] == "message_sent":
                s = e.get("data", {}).get("sentiment", "neutral")
                sentiment_counts[s] = sentiment_counts.get(s, 0) + 1

        # Messages per day (last 7 days)
        from collections import defaultdict
        daily: Dict[str, int] = defaultdict(int)
        for e in events:
            if e["type"] == "message_sent":
                day = e["timestamp"][:10]
                daily[day] += 1

        return {
            "total_sessions": len(sessions),
            "messages_sent": messages_sent,
            "tickets_raised": tickets,
            "avg_csat": avg_csat,
            "intent_distribution": intent_counts,
            "sentiment_distribution": sentiment_counts,
            "daily_messages": dict(sorted(daily.items())[-7:]),
        }

    # ── Helpers ──
    @staticmethod
    def _load(path: str, default):
        if os.path.exists(path):
            with open(path) as f:
                return json.load(f)
        return default

    @staticmethod
    def _save(path: str, data):
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
