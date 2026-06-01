# ShopBot Pro — AI-Powered E-Commerce Customer Support System

> **B.Tech Final Year Internship Project**
> Domain: Artificial Intelligence & Machine Learning

---

## Project Overview

ShopBot Pro is an end-to-end AI-powered customer support chatbot for an e-commerce platform. It combines classical NLP/ML techniques with a modern Large Language Model (LLM) to deliver accurate, multi-lingual support across order tracking, returns, payments, and more.

### Key Features

| Feature | Technology |
|---|---|
| Intelligent chat | LLaMA 3.3 70B via Groq API (streaming) |
| Intent classification | TF-IDF + Multinomial Naive Bayes |
| Sentiment analysis | Lexicon-based NLP (rule-based) |
| Multi-language support | Auto-detect: English, Hindi, Telugu |
| Support ticket system | Flask REST API + JSON persistence |
| Analytics dashboard | Chart.js + server-side aggregation |
| Conversation history | Session-backed storage |
| CSAT / feedback tracking | Event logging system |

---

## ML Architecture

```
User Message
     │
     ├─► Intent Classifier  (TF-IDF vectoriser → Multinomial NB)
     │         └─ 10 intent classes (order_status, return_refund, ...)
     │
     ├─► Sentiment Analyser  (Lexicon-based rule NLP)
     │         └─ positive | neutral | negative + compound score
     │
     └─► Groq LLM API  (LLaMA 3.3 70B, streaming SSE)
               └─ Full conversation context + system prompt
```

---

## Project Structure

```
shopbot-python/
├── app.py                   # Flask application (routes, SSE streaming)
├── requirements.txt
├── models/
│   ├── intent_classifier.py # TF-IDF + Naive Bayes pipeline
│   └── sentiment_analyzer.py# Lexicon-based sentiment analyser
├── utils/
│   ├── groq_client.py       # Groq API wrapper (streaming + blocking)
│   ├── order_manager.py     # Mock order CRUD
│   ├── ticket_manager.py    # Support ticket system
│   └── analytics.py        # Event tracking & dashboard stats
├── templates/
│   ├── index.html           # Chat UI
│   ├── history.html         # Conversation history
│   ├── tickets.html         # Support tickets
│   └── analytics.html       # Analytics dashboard
├── static/
│   ├── css/style.css
│   └── js/chat.js           # Frontend SSE streaming client
└── data/                    # Auto-created at runtime
    ├── orders.json
    ├── tickets.json
    ├── events.json
    └── conversations.json
```

---

## Setup & Run

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set your Groq API key

Get a free key at https://console.groq.com

```bash
# Linux / macOS
export GROQ_API_KEY="your_key_here"

# Windows (CMD)
set GROQ_API_KEY=your_key_here
```

> **Note:** If no key is set, the app runs in *mock mode* with pre-written demo responses. All ML features (intent classification, sentiment analysis) still work normally.

### 3. Run the server

```bash
python app.py
```

Open **http://127.0.0.1:5000** in your browser.

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Chat UI |
| `POST` | `/api/chat/stream` | SSE streaming chat |
| `POST` | `/api/chat` | Blocking chat (fallback) |
| `POST` | `/api/ticket` | Create support ticket |
| `POST` | `/api/ticket/<id>/close` | Close ticket |
| `POST` | `/api/feedback` | Submit thumbs up/down |
| `POST` | `/api/csat` | Submit CSAT score |
| `GET` | `/api/orders` | Fetch session orders |
| `GET` | `/api/analytics/stats` | Dashboard stats (JSON) |
| `POST` | `/api/intent/predict` | Live intent/sentiment demo |

---

## ML Models — Technical Notes

### Intent Classifier
- **Algorithm:** Multinomial Naive Bayes (scikit-learn)
- **Features:** TF-IDF unigrams + bigrams, max 5000 features, sublinear TF scaling
- **Classes:** 10 intent categories, ~110 training samples
- **Smoothing:** Laplace (alpha = 0.5)

### Sentiment Analyser
- **Approach:** Rule-based lexicon NLP (no training required)
- **Lexicon:** 80+ positive and negative domain-specific words
- **Features:** Negation handling, intensity modifiers, compound score normalisation
- **Output:** `positive` / `neutral` / `negative` + float score in [-1, 1]

---

## Technologies Used

- **Backend:** Python 3.11, Flask 3.1
- **ML / NLP:** scikit-learn, NumPy
- **LLM:** LLaMA 3.3 70B via Groq API
- **Frontend:** Vanilla JS (ES2020), Chart.js, CSS custom properties
- **Data:** JSON flat-file storage (no database required)
- **Streaming:** Server-Sent Events (SSE)
