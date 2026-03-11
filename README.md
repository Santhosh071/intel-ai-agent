# 🤖 Intel AI Agent

A personal AI assistant with a private document knowledge base and real-time data tools.

## Quick Start

```bash
# 1. Paste your API keys into .env
# 2. Add documents to data/ folder
# 3. Index your documents
python ingest.py

# 4. Start chatting
python main.py
```

## Tools Available

| Tool | What it does |
|------|-------------|
| Weather | Current weather for any city |
| NASA APOD | Astronomy picture of the day |
| World Time | Current time in any city |
| Crypto Price | Live BTC, ETH, and more |
| Documents | Search your own uploaded files |

## File Structure

```
intel-ai-agent/
├── .env           ← Your API keys (never commit)
├── settings.py    ← Secure config loader
├── agent.py       ← LangGraph brain
├── tools.py       ← External API tools
├── rag.py         ← Document search
├── ingest.py      ← Document indexer
├── main.py        ← Start here
└── data/          ← Drop your files here
```

## Get API Keys (all free)

- **Groq**: console.groq.com
- **OpenWeatherMap**: openweathermap.org
- **NASA**: api.nasa.gov
"# intel-ai-agent" 
"# intel-ai-agent" 
