import streamlit as st
import uuid
import io
import requests
from datetime import datetime
from loguru import logger

st.set_page_config(
    page_title = "Intel AI Agent",
    page_icon  = "🤖",
    layout     = "wide",
)

@st.cache_resource
def load_agent():
    from agent import graph
    return graph

graph = load_agent()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    st.session_state.thread_id = "intel-main-session"

with st.sidebar:
    st.markdown("## 🤖 Intel AI Agent")
    st.markdown("*Your Indian AI Assistant*")
    st.markdown("---")
    st.markdown("### 🛠️ Tools")
    st.markdown("""
- 🌤️ Weather — Any city
- 🪐 NASA APOD
- ⏰ World Time
- 💰 Crypto (INR)
- 🥇 Gold & Silver (INR)
- 📈 Stocks NSE/BSE/NYSE
- 🏦 Sensex & Nifty Live
- ⛽ Petrol & Diesel Prices
- 🏏 Cricket & IPL
- 🔍 Web Search
- 📰 India & World News
- 📚 Your Documents
    """)

    st.markdown("---")

    st.markdown("### 📁 Upload Documents")
    uploaded_files = st.file_uploader(
        "PDF, TXT, DOCX, CSV, MD",
        type                  = ["pdf", "txt", "docx", "csv", "md"],
        accept_multiple_files = True,
        key                   = "doc_uploader",
    )

    if uploaded_files:
        if st.button("📥 Index Documents", type="primary", use_container_width=True):
            _do_index(uploaded_files)

    st.markdown("---")

    st.markdown("### ⚙️ Controls")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    if st.session_state.messages:
        chat_text = "\n\n".join(
            f"{m['role'].upper()}: {m['content']}"
            for m in st.session_state.messages
        )
        st.download_button(
            label            = "💾 Export Chat",
            data             = chat_text,
            file_name        = f"intel_chat_{datetime.now().strftime('%Y%m%d_%H%M')}.txt",
            mime             = "text/plain",
            use_container_width = True,
        )

def _do_index(uploaded_files):
    import os
    import tempfile
    import re
    from pathlib import Path
    from collections import Counter
    from langchain_community.document_loaders import (
        PyPDFLoader, TextLoader, Docx2txtLoader, CSVLoader
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_qdrant import QdrantVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from settings import get_settings

    cfg = get_settings()

    with st.spinner("📚 Indexing your documents..."):
        try:
            embeddings = HuggingFaceEmbeddings(
                model_name    = cfg.EMBED_MODEL,
                model_kwargs  = {"device": "cpu"},
                encode_kwargs = {"normalize_embeddings": True},
            )
            LOADERS = {
                ".pdf" : PyPDFLoader,
                ".txt" : TextLoader,
                ".docx": Docx2txtLoader,
                ".csv" : CSVLoader,
            }
            all_chunks = []
            all_text   = ""
            file_stats = []
            splitter   = RecursiveCharacterTextSplitter(
                chunk_size    = cfg.CHUNK_SIZE,
                chunk_overlap = cfg.CHUNK_OVERLAP,
            )

            progress = st.progress(0)
            for idx, uploaded_file in enumerate(uploaded_files):
                suffix = Path(uploaded_file.name).suffix.lower()
                with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name
                try:
                    loader_class = LOADERS.get(suffix, TextLoader)
                    loader       = loader_class(tmp_path)
                    docs         = loader.load()
                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name
                        all_text += doc.page_content + " "
                    chunks = splitter.split_documents(docs)
                    all_chunks.extend(chunks)
                    file_stats.append({
                        "name"  : uploaded_file.name,
                        "pages" : len(docs),
                        "chunks": len(chunks),
                        "words" : len(all_text.split()),
                    })
                    st.caption(f"✓ {uploaded_file.name} — {len(chunks)} chunks")
                finally:
                    os.unlink(tmp_path)
                progress.progress((idx + 1) / len(uploaded_files))

            if all_chunks:
                QdrantVectorStore.from_documents(
                    documents       = all_chunks,
                    embedding       = embeddings,
                    url             = cfg.QDRANT_URL,
                    api_key         = cfg.QDRANT_API_KEY,
                    collection_name = cfg.QDRANT_COLLECTION_NAME,
                )

            st.success(
                f"✅ {len(uploaded_files)} file(s) indexed — "
                f"{len(all_chunks)} chunks uploaded"
            )

            with st.expander("📊 Document Analytics", expanded=True):
                col1, col2, col3 = st.columns(3)
                total_words = len(all_text.split())
                total_pages = sum(f["pages"] for f in file_stats)
                col1.metric("📄 Pages",  total_pages)
                col2.metric("📝 Words",  f"{total_words:,}")
                col3.metric("🔢 Chunks", len(all_chunks))

                words    = re.findall(r'\b[a-zA-Z]{4,}\b', all_text.lower())
                stopwords = {
                    "this","that","with","from","they","have","been","will",
                    "your","more","also","than","then","when","were","what",
                    "which","about","there","their","these","those","would",
                    "could","should","after","before","into","over","under",
                }
                filtered     = [w for w in words if w not in stopwords]
                top_keywords = Counter(filtered).most_common(10)

                if top_keywords:
                    st.markdown("**🔑 Top Keywords:**")
                    st.markdown("  ·  ".join(
                        f"`{w}` ({c})" for w, c in top_keywords
                    ))

                try:
                    from wordcloud import WordCloud
                    import matplotlib.pyplot as plt
                    wc  = WordCloud(
                        width            = 600,
                        height           = 250,
                        background_color = "white",
                        max_words        = 80,
                        colormap         = "Blues",
                    ).generate(all_text)
                    fig, ax = plt.subplots(figsize=(8, 3))
                    ax.imshow(wc, interpolation="bilinear")
                    ax.axis("off")
                    st.pyplot(fig)
                    plt.close()
                except Exception as e:
                    st.caption(f"Word cloud unavailable: {e}")

                st.markdown("**📂 File Breakdown:**")
                for f in file_stats:
                    st.caption(
                        f"📄 {f['name']} — "
                        f"{f['pages']} page(s), "
                        f"{f['chunks']} chunks"
                    )

        except Exception as e:
            st.error(f"❌ Indexing failed: {e}")


tab1, tab2 = st.tabs(["💬 Chat", "📊 Live Dashboard"])


with tab1:
    st.markdown("## 🤖 Intel AI Agent")
    st.markdown("*Your personal Indian AI assistant — documents + real-time data*")
    st.markdown("---")

    # Chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Chat input
    prompt = st.chat_input(
        "Ask anything..."
    )

    if prompt:
        st.session_state.messages.append({
            "role"   : "user",
            "content": prompt
        })
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            placeholder   = st.empty()
            full_response = ""
            try:
                config = {
                    "configurable": {
                        "thread_id": st.session_state.thread_id
                    }
                }
                for chunk in graph.stream(
                    {"messages": [{"role": "user", "content": prompt}]},
                    config      = config,
                    stream_mode = "values",
                ):
                    messages = chunk.get("messages", [])
                    if messages:
                        last = messages[-1]
                        if hasattr(last, "content") and last.content:
                            if not hasattr(last, "tool_calls") or not last.tool_calls:
                                if last.content != full_response:
                                    full_response = last.content
                                    placeholder.markdown(full_response + "▌")
                placeholder.markdown(full_response)

            except Exception as e:
                full_response = f"⚠️ Error: {str(e)}"
                placeholder.markdown(full_response)
                logger.error(f"Agent error: {e}")

        st.session_state.messages.append({
            "role"   : "assistant",
            "content": full_response
        })

with tab2:
    st.markdown("## 📊 Live Market Dashboard")
    st.markdown("*All prices in Indian Rupees (₹)*")
    st.markdown("---")

    if st.button("🔄 Refresh All Data", type="primary"):
        st.rerun()

    st.caption(f"Last updated: {datetime.now().strftime('%d %b %Y, %I:%M %p')}")

    st.markdown("### 🏦 Indian Stock Markets")
    try:
        import yfinance as yf

        def _get_inr_rate():
            try:
                return float(
                    yf.Ticker("USDINR=X").history(period="1d")["Close"].iloc[-1]
                )
            except Exception:
                return 83.5

        def _fmt(v):
            if v >= 10_000_000: return f"₹{v/10_000_000:.2f} Cr"
            elif v >= 100_000:  return f"₹{v/100_000:.2f} L"
            else:               return f"₹{v:,.2f}"

        indices = {
            "📈 Sensex"    : "^BSESN",
            "📊 Nifty 50"  : "^NSEI",
            "🏦 Nifty Bank": "^NSEBANK",
            "💻 Nifty IT"  : "^CNXIT",
        }
        cols = st.columns(4)
        for col, (name, sym) in zip(cols, indices.items()):
            try:
                hist = yf.Ticker(sym).history(period="1d")
                if not hist.empty:
                    price = hist["Close"].iloc[-1]
                    openp = hist["Open"].iloc[-1]
                    chg   = ((price - openp) / openp) * 100
                    col.metric(name, _fmt(price), f"{chg:+.2f}%")
                else:
                    col.metric(name, "N/A", "")
            except Exception:
                col.metric(name, "N/A", "")
    except Exception as e:
        st.error(f"Market data error: {e}")

    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 🥇 Precious Metals (INR)")
        metals = {
            "Gold"    : "GC=F",
            "Silver"  : "SI=F",
            "Platinum": "PL=F",
        }
        try:
            inr_rate = _get_inr_rate()
            for name, sym in metals.items():
                try:
                    hist = yf.Ticker(sym).history(period="1d")
                    if not hist.empty:
                        price_usd = hist["Close"].iloc[-1]
                        open_usd  = hist["Open"].iloc[-1]
                        price_inr = price_usd * inr_rate
                        open_inr  = open_usd  * inr_rate
                        chg       = ((price_inr - open_inr) / open_inr) * 100
                        per_10g   = (price_inr / 31.1035) * 10
                        st.metric(
                            f"{name} (per 10g)",
                            _fmt(per_10g),
                            f"{chg:+.2f}%"
                        )
                except Exception:
                    st.metric(name, "N/A", "")
        except Exception as e:
            st.error(f"Metals error: {e}")

    with col_right:
        st.markdown("### ⛽ Fuel Prices Today")
        FUEL = {
            "Chennai"  : {"petrol": 102.63, "diesel": 94.24},
            "Mumbai"   : {"petrol": 104.19, "diesel": 92.15},
            "Delhi"    : {"petrol": 94.72,  "diesel": 87.62},
            "Bangalore": {"petrol": 102.86, "diesel": 88.94},
            "Hyderabad": {"petrol": 107.41, "diesel": 95.65},
            "Kolkata"  : {"petrol": 103.94, "diesel": 90.76},
        }
        for city, prices in FUEL.items():
            st.markdown(
                f"**{city}** — "
                f"⛽ Petrol: ₹{prices['petrol']} | "
                f"🛢️ Diesel: ₹{prices['diesel']}"
            )

    st.markdown("---")

    st.markdown("### 🏢 Top Indian Stocks")
    top_stocks = {
        "Reliance" : "RELIANCE.NS",
        "TCS"      : "TCS.NS",
        "HDFC Bank": "HDFCBANK.NS",
        "Infosys"  : "INFY.NS",
        "Wipro"    : "WIPRO.NS",
        "Adani"    : "ADANIENT.NS",
    }
    scols = st.columns(3)
    for i, (name, sym) in enumerate(top_stocks.items()):
        col = scols[i % 3]
        try:
            hist = yf.Ticker(sym).history(period="1d")
            if not hist.empty:
                price = hist["Close"].iloc[-1]
                openp = hist["Open"].iloc[-1]
                chg   = ((price - openp) / openp) * 100
                col.metric(f"🏢 {name}", _fmt(price), f"{chg:+.2f}%")
            else:
                col.metric(f"🏢 {name}", "N/A", "")
        except Exception:
            col.metric(f"🏢 {name}", "N/A", "")

    st.markdown("---")

    ncol1, ncol2 = st.columns(2)

    with ncol1:
        st.markdown("### 📰 India News")
        try:
            from settings import get_settings
            cfg = get_settings()
            if cfg.NEWSAPI_KEY:
                articles = []
                for q in ["India politics economy", "India cricket technology"]:
                    if len(articles) >= 5:
                        break
                    resp = requests.get(
                        "https://newsapi.org/v2/everything",
                        params={
                            "q"       : q,
                            "apiKey"  : cfg.NEWSAPI_KEY,
                            "pageSize": 3,
                            "sortBy"  : "publishedAt",
                            "language": "en",
                        },
                        timeout=10
                    )
                    articles.extend(resp.json().get("articles", []))

                seen  = set()
                count = 0
                for a in articles:
                    title  = a.get("title", "")
                    url    = a.get("url", "")
                    source = a.get("source", {}).get("name", "")
                    if title and title not in seen:
                        seen.add(title)
                        count += 1
                        st.markdown(f"**{count}.** [{title}]({url})")
                        st.caption(source)
                    if count >= 5:
                        break

                if count == 0:
                    st.caption("No India news available right now.")
            else:
                st.caption("Set NEWSAPI_KEY in .env for live news")
        except Exception as e:
            st.error(f"India news error: {e}")

    with ncol2:
        st.markdown("### 🌍 International News")
        try:
            if cfg.NEWSAPI_KEY:
                resp = requests.get(
                    "https://newsapi.org/v2/everything",
                    params={
                        "q"       : "world news today",
                        "apiKey"  : cfg.NEWSAPI_KEY,
                        "pageSize": 5,
                        "sortBy"  : "publishedAt",
                        "language": "en",
                    },
                    timeout=10
                )
                articles = resp.json().get("articles", [])
                for i, a in enumerate(articles[:5], 1):
                    title  = a.get("title", "")
                    url    = a.get("url", "")
                    source = a.get("source", {}).get("name", "")
                    st.markdown(f"**{i}.** [{title}]({url})")
                    st.caption(source)
            else:
                st.caption("Set NEWSAPI_KEY in .env for live news")
        except Exception as e:
            st.error(f"International news error: {e}")