# 🤖 Intel AI Agent

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.55+-red?logo=streamlit)
![LangGraph](https://img.shields.io/badge/LangGraph-1.1+-green)
![Groq](https://img.shields.io/badge/LLM-Groq-orange)
![Cost](https://img.shields.io/badge/Cost-₹0.00%2Fmonth-brightgreen)
![License](https://img.shields.io/badge/License-MIT-yellow)

A personal AI assistant built with **LangGraph** and **LangChain** that combines a private document knowledge base (RAG) with 12 real-time tools — Indian markets, live news, cricket, crypto, weather and more. Runs entirely free and deploys on Streamlit Cloud.

---

## ✨ Features

### 🧠 AI & Document Intelligence
- **Private RAG System** — Upload PDF, DOCX, TXT, CSV and ask questions from your own files
- **Source Citations** — Every answer includes exact file name and page number
- **MMR Search** — Diverse, non-redundant retrieval from your knowledge base
- **Persistent Memory** — Conversation history stored in PostgreSQL, survives restarts
- **Streaming Responses** — Answers appear word by word in real time
- **Document Analytics** — Word cloud, top keywords, page and chunk stats on upload

### 🇮🇳 Indian Market Tools (INR First, Always)
- **Sensex & Nifty Live** — BSE Sensex, Nifty 50, Nifty Bank, Nifty IT
- **Top Indian Stocks** — Reliance, TCS, HDFC Bank, Infosys, Wipro, Adani live prices
- **Gold & Silver** — Per 10g prices in ₹ with daily change
- **Petrol & Diesel** — Today's fuel prices for 6 major Indian cities
- **Crypto** — Bitcoin, Ethereum, and more — INR shown first, USD secondary

### 🌐 Live Data Tools
- **Weather** — Current conditions for any city worldwide
- **Web Search** — Live internet search via Tavily
- **India & World News** — Top 5 headlines from both, side by side
- **Cricket & IPL** — Live scores, match results, team info
- **NASA APOD** — Daily astronomy picture with description
- **World Time** — Current time in 60+ cities globally

### 📊 Live Dashboard
- One-click auto-refreshing market dashboard in the browser
- Indian indices, precious metals, top stocks, fuel prices all in one view
- India news and international news side by side

### 🌐 Multi-Language Support
- Automatically detects and responds in the user's language
- Supports: English · தமிழ் · हिंदी · తెలుగు · മലയാളം · বাংলা

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose | Cost |
|---|---|---|---|
| LLM | Groq — llama-3.3-70b | AI reasoning and responses | Free |
| Embeddings | HuggingFace all-MiniLM-L6-v2 | Document vectorization | Free (runs locally) |
| Agent Framework | LangGraph + LangChain | Agent state machine and tool routing | Free |
| Vector Database | Qdrant Cloud | Semantic document search | Free 1GB |
| Memory Database | Supabase PostgreSQL | Persistent conversation history | Free 500MB |
| Caching | Upstash Redis | API response caching | Free 10K/day |
| Web Search | Tavily | Live internet search | Free 1000/month |
| News | NewsAPI | Current headlines | Free 100/day |
| Market Data | yfinance | Stocks, metals, indices | Free unlimited |
| Cricket | CricAPI | Live scores and IPL | Free 100/day |
| Frontend | Streamlit | Browser chat UI and dashboard | Free |
| Deployment | Streamlit Community Cloud | Public hosting | Free |

**Total monthly cost: ₹0.00** 🎉

---

## 🏗️ Architecture

```
User (Browser / Mobile / Terminal)
            ↓
  Streamlit Community Cloud
            ↓
┌───────────────────────────────────────────┐
│     LangGraph Agent State Machine         │
│                                           │
│  Input → Chatbot Node → Tool Decision     │
│               ↓                           │
│          Tool Node executes               │
│               ↓                           │
│  Chatbot Node → Streamed Final Answer     │
└───────────────────────────────────────────┘
        ↓                    ↓
┌──────────────┐    ┌────────────────────┐
│  Tools Layer │    │    RAG Layer       │
│              │    │                    │
│  Weather     │    │  HuggingFace       │
│  NASA APOD   │    │  Embeddings        │
│  World Time  │    │       ↓            │
│  Crypto      │    │  Qdrant Cloud      │
│  Gold/Silver │    │  Vector Search     │
│  Markets     │    │       ↓            │
│  Fuel Prices │    │  MMR Retrieval     │
│  Cricket     │    │       ↓            │
│  Web Search  │    │  Source Citations  │
│  News        │    │                    │
└──────────────┘    └────────────────────┘
            ↓
┌───────────────────────────────────────────┐
│           Storage Layer                   │
│  Supabase PostgreSQL — Conversation Memory│
│  Upstash Redis       — API Cache          │
└───────────────────────────────────────────┘
            ↓
┌───────────────────────────────────────────┐
│           Config Layer                    │
│  settings.py — pydantic-settings          │
│  .env        — All keys (never in code)   │
└───────────────────────────────────────────┘
```

---

## 📁 Project Structure

```
intel-ai-agent/
│
├── .env                  ← API keys — never commit this
├── .env.example          ← Template with placeholder values
├── .gitignore            ← Protects secrets and data from Git
├── requirements.txt      ← All Python dependencies
├── README.md             ← This file
│
├── settings.py           ← Secure config via pydantic-settings
├── agent.py              ← LangGraph brain — routes to 12 tools
├── tools.py              ← All 11 external API tool definitions
├── rag.py                ← Qdrant Cloud vector search tool
├── ingest.py             ← Document ingestion pipeline
├── main.py               ← Terminal streaming chat loop
├── streamlit_app.py      ← Browser UI + Live Dashboard
│
├── data/                 ← Add your PDF, DOCX, TXT files here
│   └── sample.txt        ← Sample document to test RAG
├── faiss_index/          ← Local FAISS index (auto-generated)
└── logs/                 ← Application logs (auto-generated)
```

---

## 🚀 Getting Started

### Prerequisites
- Python 3.11 or higher
- Git

### 1. Clone the Repository
```bash
git clone https://github.com/yourusername/intel-ai-agent.git
cd intel-ai-agent
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac / Linux
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure API Keys
```bash
# Windows
copy .env.example .env

# Mac / Linux
cp .env.example .env

# Now open .env and paste your real API keys
```

### 5. Index Your Documents
```bash
# Add your PDF / DOCX / TXT files to the data/ folder, then:
python ingest.py
```

### 6. Run the Agent

**Terminal:**
```bash
python main.py
```

**Browser:**
```bash
streamlit run streamlit_app.py
```

---

## 🔑 Environment Variables

Create a `.env` file in the root folder:

```env
# ── Required ──────────────────────────────────────
GROQ_API_KEY=your_groq_key
OPENWEATHER_API_KEY=your_openweather_key

# ── Optional (safe defaults exist) ───────────────
NASA_API_KEY=DEMO_KEY

# ── Model Config ──────────────────────────────────
LLM_MODEL=llama-3.3-70b-versatile
EMBED_MODEL=sentence-transformers/all-MiniLM-L6-v2
CHUNK_SIZE=800
CHUNK_OVERLAP=150
RETRIEVAL_K=5

# ── Qdrant Cloud ──────────────────────────────────
QDRANT_API_KEY=your_qdrant_key
QDRANT_URL=https://your-cluster.qdrant.io:6333
QDRANT_COLLECTION_NAME=intel_agent_docs

# ── Supabase ──────────────────────────────────────
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your_supabase_anon_key
DATABASE_URL=postgresql://postgres:password@pooler.supabase.com:6543/postgres

# ── Upstash Redis ─────────────────────────────────
REDIS_URL=https://your-redis.upstash.io
REDIS_TOKEN=your_redis_token

# ── Tool APIs ─────────────────────────────────────
TAVILY_API_KEY=tvly-your_key
NEWSAPI_KEY=your_newsapi_key
ALPHAVANTAGE_KEY=your_alphavantage_key
CRICKETDATA_KEY=your_cricketdata_key
```

---

## 🔑 API Keys Reference

| Service | Purpose | Signup Link | Free Tier |
|---|---|---|---|
| Groq | LLM inference | console.groq.com | 100K tokens/day |
| OpenWeatherMap | Weather data | openweathermap.org | 1,000 calls/day |
| NASA | Astronomy picture | api.nasa.gov | Unlimited |
| Qdrant Cloud | Vector database | cloud.qdrant.io | 1GB storage |
| Supabase | PostgreSQL memory | supabase.com | 500MB database |
| Upstash Redis | API caching | console.upstash.com | 10K commands/day |
| Tavily | Web search | tavily.com | 1,000 searches/month |
| NewsAPI | News headlines | newsapi.org | 100 requests/day |
| Alpha Vantage | Stock data | alphavantage.co | 25 requests/day |
| CricAPI | Cricket scores | cricapi.com | 100 requests/day |
| yfinance | Stocks and metals | No key needed | Unlimited |

---

## 💬 Example Queries

```
# Indian Markets
What is Sensex today?
What is the price of gold per 10g?
Petrol price in Chennai?
What is TCS stock price?

# Crypto
What is the price of bitcoin in rupees?

# News & Search
What is happening in India today?
Search the web for latest AI news

# Cricket
Show me live cricket scores
What is IPL 2026 schedule?

# Documents
What does my document say about machine learning?

# Multi-Language
தமிழில் சொல்லுங்கள் - இன்று தங்கம் விலை என்ன?
हिंदी में बताओ - आज का मौसम कैसा है दिल्ली में?
```

---

## 🔒 Security

- API keys stored only in `.env` locally — never in code
- `.env` listed in `.gitignore` — never committed to Git
- When deployed — keys stored in Streamlit Secrets Manager
- `settings.py` validates all keys at startup via pydantic-settings
- Code reads keys only via `get_settings()` — never `os.environ` directly

---

*Built with ❤️ in India — Total infrastructure cost: ₹0.00/month*
