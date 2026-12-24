"""Thin wrapper around the local Chroma vector store.

Kept separate from ingest.py and tools.py so both can share one
connection/collection setup without duplicating config.
"""

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

import config

_client = None
_collection = None
_embedding_fn = None


def get_embedding_function():
    """Return the shared local embedding function, so callers (ingest.py)
    can embed arbitrary text directly instead of going through a
    collection's automatic document embedding."""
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
    """Return the shared Chroma collection, creating it on first use.

    Uses a local sentence-transformers embedding function, so embedding
    happens on-device with no network calls once the model is cached.
    """
    global _collection
    if _collection is None:
        _collection = get_client().get_or_create_collection(
            name=config.COLLECTION_NAME,
            embedding_function=get_embedding_function(),
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def reset_collection():
    """Delete and recreate the collection (used by `ingest.py --reset`)."""
    global _collection
    client = get_client()
    try:
        client.delete_collection(config.COLLECTION_NAME)
    except Exception:
        pass
    _collection = None
    return get_collection()
