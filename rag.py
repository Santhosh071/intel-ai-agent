import os
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.tools import tool
from loguru import logger
from settings import get_settings

settings = get_settings()

logger.info(f"Loading embedding model: {settings.EMBED_MODEL}")
embeddings = HuggingFaceEmbeddings(
    model_name=settings.EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = None

def _load_vectorstore():
    global vectorstore
    index_path = settings.INDEX_PATH
    if Path(index_path).exists():
        try:
            vectorstore = FAISS.load_local(
                index_path,
                embeddings,
                allow_dangerous_deserialization=True,
            )
            logger.info(f"FAISS index loaded from: {index_path}")
        except Exception as e:
            logger.warning(f"Could not load FAISS index: {e}")
            vectorstore = None
    else:
        logger.warning(
            f"No FAISS index found at '{index_path}'. "
            "Run ingest.py first to create it."
        )
_load_vectorstore()

@tool
def query_vector_db(query: str) -> str:
    """
    Search your personal knowledge base of uploaded documents.
    Use this when asked about anything that might be in your documents,
    notes, PDFs, or uploaded files.
    """
    logger.info(f"Tool: query_vector_db | query={query[:60]}...")

    if vectorstore is None:
        return (
            "The knowledge base is empty. "
            "Please add documents to the data/ folder and run: python ingest.py"
        )

    try:
        retriever = vectorstore.as_retriever(
            search_type="mmr",
            search_kwargs={
                "k": settings.RETRIEVAL_K,
                "fetch_k": settings.RETRIEVAL_K * 3,
                "lambda_mult": 0.7,
            },
        )
        docs = retriever.invoke(query)
        if not docs:
            return "No relevant content found in the knowledge base for this query."
        results = []
        for i, doc in enumerate(docs, 1):
            source = doc.metadata.get("source", "Unknown file")
            page   = doc.metadata.get("page", "")
            fname  = Path(source).name if source != "Unknown file" else source
            page_info = f" · Page {int(page)+1}" if page != "" else ""
            results.append(
                f"[{i}] Source: {fname}{page_info}\n{doc.page_content.strip()}"
            )
        return "\n\n".join(results)
    except Exception as e:
        logger.error(f"query_vector_db failed: {e}")
        return f"Error searching knowledge base: {str(e)}"