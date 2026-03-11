from pathlib import Path
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_core.tools import tool
from loguru import logger
from settings import get_settings

settings = get_settings()

logger.info(f"Loading embedding model: {settings.EMBED_MODEL}")
embeddings = HuggingFaceEmbeddings(
    model_name    = settings.EMBED_MODEL,
    model_kwargs  = {"device": "cpu"},
    encode_kwargs = {"normalize_embeddings": True},
)

vectorstore = None

def _load_vectorstore():
    global vectorstore
    if not settings.QDRANT_API_KEY or not settings.QDRANT_URL:
        logger.warning(
            "QDRANT_API_KEY or QDRANT_URL not set. "
            "Document search will be unavailable."
        )
        return
    try:
        vectorstore = QdrantVectorStore.from_existing_collection(
            embedding       = embeddings,
            url             = settings.QDRANT_URL,
            api_key         = settings.QDRANT_API_KEY,
            collection_name = settings.QDRANT_COLLECTION_NAME,
        )
        logger.info(f"✓ Connected to Qdrant collection: {settings.QDRANT_COLLECTION_NAME}")
    except Exception as e:
        logger.warning(f"Could not connect to Qdrant: {e}")
        vectorstore = None

_load_vectorstore()

@tool
def query_vector_db(query: str) -> str:
    """
    Search the personal knowledge base of uploaded documents.
    Use this when asked about anything that might be in the
    user's documents, notes, PDFs, or uploaded files.
    Always returns the source file and page number.
    """
    logger.info(f"Tool: query_vector_db | query={query[:60]}...")

    if vectorstore is None:
        return (
            "Knowledge base is not available. "
            "Please check your QDRANT_API_KEY and QDRANT_URL in .env "
            "and run: python ingest.py"
        )

    try:
        retriever = vectorstore.as_retriever(
            search_type   = "mmr",
            search_kwargs = {
                "k"           : settings.RETRIEVAL_K,
                "fetch_k"     : settings.RETRIEVAL_K * 3,
                "lambda_mult" : 0.7,
            },
        )

        docs = retriever.invoke(query)

        if not docs:
            return "No relevant content found in the knowledge base for this query."

        results = []
        for i, doc in enumerate(docs, 1):
            source    = doc.metadata.get("source", "Unknown file")
            page      = doc.metadata.get("page", "")
            fname     = Path(source).name if source != "Unknown file" else source
            page_info = f" · Page {int(page) + 1}" if page != "" else ""
            results.append(
                f"[{i}] Source: {fname}{page_info}\n{doc.page_content.strip()}"
            )

        return "\n\n".join(results)

    except Exception as e:
        logger.error(f"query_vector_db failed: {e}")
        return f"Error searching knowledge base: {str(e)}"