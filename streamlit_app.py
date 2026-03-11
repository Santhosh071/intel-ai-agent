import streamlit as st
import uuid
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
    st.session_state.thread_id = str(uuid.uuid4())[:8]

if "session_name" not in st.session_state:
    st.session_state.session_name = None

with st.sidebar:
    st.markdown("## 🤖 Intel AI Agent")
    st.markdown("---")

    st.markdown("### 🛠️ Available Tools")
    st.markdown("""
    - 🌤️ **Weather** — Any city
    - 🪐 **NASA APOD** — Daily astronomy
    - ⏰ **World Time** — Any timezone
    - 💰 **Crypto Price** — Live rates
    - 🔍 **Web Search** — Live internet
    - 📰 **News** — Current events
    - 📚 **Documents** — Your knowledge base
    """)

    st.markdown("---")
    st.markdown("### 👤 Your Session")

    if st.session_state.session_name:
        st.success(f"Logged in as: **{st.session_state.session_name}**")
        st.caption(f"Thread ID: `{st.session_state.thread_id}`")
    else:
        name_input = st.text_input("Enter your name:")
        if st.button("Start Session", type="primary"):
            if name_input.strip():
                st.session_state.session_name = name_input.strip()
                st.session_state.thread_id    = f"user_{name_input.strip().lower().replace(' ', '_')}"
                st.rerun()

    st.markdown("---")

    st.markdown("---")
st.markdown("### 📁 Upload Documents")

uploaded_files = st.file_uploader(
    "Drop files here to add to knowledge base",
    type    = ["pdf", "txt", "docx", "csv", "md"],
    accept_multiple_files = True,
)

if uploaded_files and st.button("📥 Index Documents", type="primary"):
    import os
    import tempfile
    from pathlib import Path
    from langchain_community.document_loaders import (
        PyPDFLoader, TextLoader, Docx2txtLoader, CSVLoader
    )
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_qdrant import QdrantVectorStore
    from langchain_huggingface import HuggingFaceEmbeddings
    from settings import get_settings

    settings = get_settings()

    with st.spinner("Indexing your documents..."):
        try:
            # Load embeddings
            embeddings = HuggingFaceEmbeddings(
                model_name    = settings.EMBED_MODEL,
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
            splitter   = RecursiveCharacterTextSplitter(
                chunk_size    = settings.CHUNK_SIZE,
                chunk_overlap = settings.CHUNK_OVERLAP,
            )

            for uploaded_file in uploaded_files:
                suffix = Path(uploaded_file.name).suffix.lower()

                # Save to temp file so loaders can read it
                with tempfile.NamedTemporaryFile(
                    delete = False,
                    suffix = suffix
                ) as tmp:
                    tmp.write(uploaded_file.read())
                    tmp_path = tmp.name

                try:
                    loader_class = LOADERS.get(suffix, TextLoader)
                    loader       = loader_class(tmp_path)
                    docs         = loader.load()

                    for doc in docs:
                        doc.metadata["source"] = uploaded_file.name

                    chunks = splitter.split_documents(docs)
                    all_chunks.extend(chunks)
                    st.caption(f"✓ Loaded: {uploaded_file.name} ({len(chunks)} chunks)")

                finally:
                    os.unlink(tmp_path)  # delete temp file

            # Upload to Qdrant
            if all_chunks:
                QdrantVectorStore.from_documents(
                    documents       = all_chunks,
                    embedding       = embeddings,
                    url             = settings.QDRANT_URL,
                    api_key         = settings.QDRANT_API_KEY,
                    collection_name = settings.QDRANT_COLLECTION_NAME,
                )
                st.success(
                    f"✅ Indexed {len(uploaded_files)} file(s) — "
                    f"{len(all_chunks)} chunks uploaded to knowledge base!"
                )
                st.info("Now ask questions about your documents in the chat.")

        except Exception as e:
            st.error(f"Indexing failed: {e}")

    if st.button("🗑️ Clear Chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("---")
    st.markdown("### 📊 Stats")
    st.caption(f"Messages: {len(st.session_state.messages)}")

st.markdown("## 🤖 Intel AI Agent")
st.markdown("*Your personal AI assistant — documents + real-time data*")
st.markdown("---")

if not st.session_state.session_name:
    st.info("👈 Enter your name in the sidebar to start chatting.")
    st.stop()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask me anything..."):

    # Add user message to history
    st.session_state.messages.append({
        "role"   : "user",
        "content": prompt
    })

    # Display user message
    with st.chat_message("user"):
        st.markdown(prompt)

    # Get agent response with streaming
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response        = ""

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
                                response_placeholder.markdown(full_response + "▌")

            response_placeholder.markdown(full_response)

        except Exception as e:
            full_response = f"⚠️ Error: {str(e)}"
            response_placeholder.markdown(full_response)
            logger.error(f"Streamlit agent error: {e}")

    # Add assistant response to history
    st.session_state.messages.append({
        "role"   : "assistant",
        "content": full_response
    })