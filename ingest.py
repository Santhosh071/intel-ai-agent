import sys
from pathlib import Path
from loguru import logger
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams
from langchain_community.document_loaders import (
    PyPDFLoader,
    TextLoader,
    Docx2txtLoader,
    CSVLoader,
    BSHTMLLoader,
    UnstructuredMarkdownLoader,
)
from settings import get_settings

settings = get_settings()

LOADERS = {
    ".pdf":  PyPDFLoader,
    ".txt":  TextLoader,
    ".docx": Docx2txtLoader,
    ".csv":  CSVLoader,
    ".html": BSHTMLLoader,
    ".htm":  BSHTMLLoader,
    ".md":   UnstructuredMarkdownLoader,
}


def load_documents(data_path: str) -> list:
    """Load all supported documents from the data folder."""
    documents = []
    data_dir  = Path(data_path)

    if not data_dir.exists():
        logger.error(f"Data folder not found: {data_path}")
        sys.exit(1)

    files     = list(data_dir.rglob("*"))
    supported = [f for f in files if f.suffix.lower() in LOADERS and f.is_file()]

    if not supported:
        logger.warning(f"No supported documents found in {data_path}/")
        sys.exit(1)

    logger.info(f"Found {len(supported)} documents to ingest")

    for file in supported:
        try:
            loader_class = LOADERS[file.suffix.lower()]
            loader       = loader_class(str(file))
            docs         = loader.load()
            for doc in docs:
                doc.metadata["source"] = str(file)
            documents.extend(docs)
            logger.success(f"  ✓ Loaded: {file.name} ({len(docs)} pages/sections)")
        except Exception as e:
            logger.warning(f"  ⚠ Skipped {file.name}: {e}")

    return documents

def split_documents(documents: list) -> list:
    """Split documents into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size      = settings.CHUNK_SIZE,
        chunk_overlap   = settings.CHUNK_OVERLAP,
        length_function = len,
        separators      = ["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunks")
    return chunks

def get_embeddings():
    """Load HuggingFace embedding model."""
    logger.info(f"Loading embedding model: {settings.EMBED_MODEL}")
    return HuggingFaceEmbeddings(
        model_name    = settings.EMBED_MODEL,
        model_kwargs  = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

def upload_to_qdrant(chunks: list, embeddings) -> None:
    """Upload document chunks to Qdrant Cloud."""

    if not settings.QDRANT_API_KEY or not settings.QDRANT_URL:
        logger.error(
            "QDRANT_API_KEY or QDRANT_URL not set in .env\n"
            "Get them from: cloud.qdrant.io"
        )
        sys.exit(1)

    logger.info(f"Connecting to Qdrant Cloud: {settings.QDRANT_URL}")

    client = QdrantClient(
        url     = settings.QDRANT_URL,
        api_key = settings.QDRANT_API_KEY,
    )

    existing = [c.name for c in client.get_collections().collections]

    if settings.QDRANT_COLLECTION_NAME not in existing:
        logger.info(f"Creating collection: {settings.QDRANT_COLLECTION_NAME}")
        client.create_collection(
            collection_name = settings.QDRANT_COLLECTION_NAME,
            vectors_config  = VectorParams(
                size     = 384,
                distance = Distance.COSINE,
            ),
        )
        logger.success(f"✓ Collection created: {settings.QDRANT_COLLECTION_NAME}")
    else:
        logger.info(f"Collection already exists: {settings.QDRANT_COLLECTION_NAME}")

    logger.info(f"Uploading {len(chunks)} chunks to Qdrant Cloud...")

    QdrantVectorStore.from_documents(
        documents       = chunks,
        embedding       = embeddings,
        url             = settings.QDRANT_URL,
        api_key         = settings.QDRANT_API_KEY,
        collection_name = settings.QDRANT_COLLECTION_NAME,
    )

    logger.success(f"✓ Uploaded {len(chunks)} chunks to Qdrant Cloud")

if __name__ == "__main__":
    logger.info("═" * 50)
    logger.info("INTEL AI AGENT — Document Ingestion (Phase 2)")
    logger.info("═" * 50)

    logger.info(f"Loading documents from: {settings.DATA_PATH}/")
    docs   = load_documents(settings.DATA_PATH)
    logger.info(f"Total pages/sections loaded: {len(docs)}")

    chunks     = split_documents(docs)
    embeddings = get_embeddings()

    upload_to_qdrant(chunks, embeddings)

    logger.success("═" * 50)
    logger.success("✓ Knowledge base uploaded to Qdrant Cloud!")
    logger.success(f"  Documents : {len(docs)}")
    logger.success(f"  Chunks    : {len(chunks)}")
    logger.success(f"  Collection: {settings.QDRANT_COLLECTION_NAME}")
    logger.success("\nNow run: python main.py")
    logger.success("═" * 50)