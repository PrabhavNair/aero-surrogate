"""Chroma setup shared by ingest.py and tools.py."""

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import config

_client = None
_collection = None
_embedding_fn = None


def get_embedding_function():
    """Shared local embedding function, so ingest.py can embed text directly."""
    global _embedding_fn
    if _embedding_fn is None:
        _embedding_fn = SentenceTransformerEmbeddingFunction(
            model_name=config.EMBEDDING_MODEL_NAME
        )
    return _embedding_fn


def get_client():
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=config.CHROMA_DIR)
    return _client


def get_collection():
    """Return the shared collection, creating it if needed."""
    global _collection
    if _collection is None:
        _collection = get_client().get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def reset_collection():
    """Delete and recreate the collection."""
    global _collection
    client = get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    return get_collection()
