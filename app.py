"""
ShopBot Pro — AI-Powered E-Commerce Customer Support System
Final Year B.Tech Internship Project
"""

import os
import json
import uuid
import time
import logging
from datetime import datetime
from flask import (
    Flask, render_template, request, jsonify,
    Response, stream_with_context, session
)
from models.intent_classifier import IntentClassifier
from models.sentiment_analyzer import SentimentAnalyzer
from utils.order_manager import OrderManager
from utils.ticket_manager import TicketManager
from utils.analytics import AnalyticsEngine
from utils.groq_client import GroqClient

# ──────────────────────────────────────────────
# App Setup
# ──────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "shopbot-dev-secret-2024")

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# ── Initialise ML components ──
intent_clf = IntentClassifier()
sentiment_clf = SentimentAnalyzer()
order_mgr = OrderManager()
ticket_mgr = TicketManager()
analytics = AnalyticsEngine()
groq = GroqClient()


# ──────────────────────────────────────────────
# Routes — Pages
# ──────────────────────────────────────────────
@app.route("/")
def index():
    if "session_id" not in session:
        session["session_id"] = "sess_" + uuid.uuid4().hex[:10]
        analytics.track_event(session["session_id"], "session_start")
    orders = order_mgr.get_orders(session["session_id"])
    return render_template("index.html", orders=orders, session_id=session["session_id"])


@app.route("/history")
def history():
    convos = analytics.get_all_conversations()
    return render_template("history.html", conversations=convos)


@app.route("/tickets")
def tickets():
    all_tickets = ticket_mgr.get_all()
    return render_template("tickets.html", tickets=all_tickets)


@app.route("/analytics")
def analytics_page():
    stats = analytics.get_dashboard_stats()
    return render_template("analytics.html", stats=stats)


# ──────────────────────────────────────────────
# Routes — API
# ──────────────────────────────────────────────
@app.route("/api/chat", methods=["POST"])
def chat():
    """Non-streaming chat endpoint (fallback)."""
    data = request.get_json()
    user_msg = data.get("message", "").strip()
    history = data.get("history", [])

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    sid = session.get("session_id", "anon")

    # ── ML Analysis ──
    intent = intent_clf.predict(user_msg)
    sentiment = sentiment_clf.predict(user_msg)

    analytics.track_event(sid, "message_sent", {
        "text": user_msg[:80],
        "intent": intent,
        "sentiment": sentiment
    })

    # ── Generate Response ──
    try:
        reply = groq.chat(user_msg, history)
        analytics.track_event(sid, "message_received")
        analytics.save_message(sid, "user", user_msg, intent, sentiment)
        analytics.save_message(sid, "bot", reply)
        return jsonify({
            "reply": reply,
            "intent": intent,
            "sentiment": sentiment
        })
    except Exception as e:
        logger.error("Chat error: %s", e)
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat/stream", methods=["POST"])
def chat_stream():
    """SSE streaming chat endpoint."""
    data = request.get_json()
    user_msg = data.get("message", "").strip()
    history = data.get("history", [])

    if not user_msg:
        return jsonify({"error": "Empty message"}), 400

    sid = session.get("session_id", "anon")
    intent = intent_clf.predict(user_msg)
    sentiment = sentiment_clf.predict(user_msg)

    analytics.track_event(sid, "message_sent", {
        "text": user_msg[:80],
        "intent": intent,
        "sentiment": sentiment
    })

    def generate():
        # Send ML metadata first
        meta = json.dumps({"type": "meta", "intent": intent, "sentiment": sentiment})
        yield f"data: {meta}\n\n"

        full_text = ""
        try:
            for token in groq.stream(user_msg, history):
                full_text += token
                payload = json.dumps({"type": "token", "token": token})
                yield f"data: {payload}\n\n"
        except Exception as e:
            err = json.dumps({"type": "error", "message": str(e)})
            yield f"data: {err}\n\n"
            return

        done = json.dumps({"type": "done", "full": full_text})
        yield f"data: {done}\n\n"

        analytics.track_event(sid, "message_received")
        analytics.save_message(sid, "user", user_msg, intent, sentiment)
        analytics.save_message(sid, "bot", full_text)

    return Response(
        stream_with_context(generate()),
        mimetype="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no"
        }
    )


@app.route("/api/ticket", methods=["POST"])
def create_ticket():
    data = request.get_json()
    email = data.get("email", "").strip()
    issue = data.get("issue", "").strip()
    if not email or not issue:
        return jsonify({"error": "All fields required"}), 400

    sid = session.get("session_id", "anon")
    ticket = ticket_mgr.create(email, issue, sid)
    analytics.track_event(sid, "ticket_created", {"ticket_id": ticket["id"]})
    return jsonify(ticket)


@app.route("/api/ticket/<ticket_id>/close", methods=["POST"])
def close_ticket(ticket_id):
    success = ticket_mgr.close(ticket_id)
    if not success:
        return jsonify({"error": "Ticket not found"}), 404
    return jsonify({"status": "closed"})


@app.route("/api/feedback", methods=["POST"])
def feedback():
    data = request.get_json()
    val = data.get("value")  # 1 (thumbs up) or 0 (thumbs down)
    sid = session.get("session_id", "anon")
    analytics.track_event(sid, "feedback", {"value": val})
    return jsonify({"ok": True})


@app.route("/api/csat", methods=["POST"])
def csat():
    data = request.get_json()
    score = data.get("score")
    sid = session.get("session_id", "anon")
    analytics.mark_rated(sid, score)
    analytics.track_event(sid, "csat", {"score": score})
    return jsonify({"ok": True})


@app.route("/api/orders")
def orders():
    sid = session.get("session_id", "anon")
    return jsonify(order_mgr.get_orders(sid))


@app.route("/api/analytics/stats")
def api_stats():
    return jsonify(analytics.get_dashboard_stats())


@app.route("/api/intent/predict", methods=["POST"])
def predict_intent():
    """Expose intent classifier for demo/testing."""
    text = request.get_json().get("text", "")
    intent = intent_clf.predict(text)
    sentiment = sentiment_clf.predict(text)
    confidence = intent_clf.confidence(text)
    return jsonify({
        "text": text,
        "intent": intent,
        "sentiment": sentiment,
        "confidence": round(confidence, 4),
        "all_scores": intent_clf.all_scores(text)
    })


# ──────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("\n" + "=" * 55)
    print("  ShopBot Pro — AI Customer Support System")
    print("  B.Tech Final Year Internship Project")
    print("  Running on  http://127.0.0.1:5000")
    print("=" * 55 + "\n")
    app.run(debug=True, host="0.0.0.0", port=5000)
