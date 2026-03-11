import sys
from pathlib import Path
from loguru import logger
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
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

# LOADERS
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
    files = list(data_dir.rglob("*"))
    supported = [f for f in files if f.suffix.lower() in LOADERS and f.is_file()]

    if not supported:
        logger.warning(
            f"No supported documents found in {data_path}/\n"
            f"Supported formats: {', '.join(LOADERS.keys())}"
        )
        sys.exit(1)
    logger.info(f"Found {len(supported)} documents to ingest")

    for file in supported:
        try:
            loader_class = LOADERS[file.suffix.lower()]
            loader = loader_class(str(file))
            docs   = loader.load()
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
        chunk_size    = settings.CHUNK_SIZE,
        chunk_overlap = settings.CHUNK_OVERLAP,
        length_function = len,
        separators    = ["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    logger.info(f"Split into {len(chunks)} chunks "
                f"(size={settings.CHUNK_SIZE}, overlap={settings.CHUNK_OVERLAP})")
    return chunks

def create_vector_store(chunks: list) -> None:
    """Embed chunks and save FAISS index to disk."""
    logger.info(f"Loading embedding model: {settings.EMBED_MODEL}")
    embeddings = HuggingFaceEmbeddings(
        model_name    = settings.EMBED_MODEL,
        model_kwargs  = {"device": "cpu"},
        encode_kwargs = {"normalize_embeddings": True},
    )

    logger.info("Creating FAISS index — this may take a minute...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(settings.INDEX_PATH)
    logger.success(f"✓ FAISS index saved to: {settings.INDEX_PATH}/")

if __name__ == "__main__":
    logger.info("═" * 50)
    logger.info("INTEL AI AGENT — Document Ingestion")
    logger.info("═" * 50)
    logger.info(f"Loading documents from: {settings.DATA_PATH}/")
    docs   = load_documents(settings.DATA_PATH)
    logger.info(f"Total pages/sections loaded: {len(docs)}")
    chunks = split_documents(docs)
    create_vector_store(chunks)
    logger.success("═" * 50)
    logger.success("Knowledge base created successfully!")
    logger.success(f"  Documents : {len(docs)}")
    logger.success(f"  Chunks    : {len(chunks)}")
    logger.success(f"  Index     : {settings.INDEX_PATH}/")
    logger.success("═" * 50)