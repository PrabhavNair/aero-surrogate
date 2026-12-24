"""Load, chunk and embed files into the Chroma collection.

Usage:
    python ingest.py                # ingest config.DATA_DIRS
    python ingest.py other/folder   # also ingest another folder
    python ingest.py --reset        # wipe the collection first

Safe to re-run: chunk IDs come from file paths, so chunks are overwritten.
"""

import sys
from pathlib import Path

import config
import vector_store
from loaders import LOADER_REGISTRY


def discover_files(root: Path):
    if not root.exists():
        print(f"  [skip] folder does not exist: {root}")
        return
    for path in sorted(root.rglob("*")):
        if path.is_file():
            yield path


def ingest_folder(root: Path, collection):
    root = Path(root).resolve()
    print(f"Ingesting folder: {root}")

    total_chunks = 0
    total_files = 0
    skipped = []

    ids, texts, embed_texts, metadatas = [], [], [], []

    for path in discover_files(root):
        loader = LOADER_REGISTRY.get(path.suffix.lower())
        if loader is None:
            skipped.append(path.name)
            continue

        try:
            chunks = loader(path)
        except Exception as e:
            print(f"  [error] failed to parse {path.name}: {e}")
            continue

        if not chunks:
            continue

        rel_path = path.relative_to(root)
        for i, chunk in enumerate(chunks):
            chunk_id = f"{root.name}/{rel_path.as_posix()}::{i}"
            metadata = dict(chunk["metadata"])
            metadata["path"] = str(path)
            metadata["source_dir"] = str(root)
            ids.append(chunk_id)
            texts.append(chunk["text"])
            # Loaders may supply a denser text to embed than the one stored.
            embed_texts.append(chunk.get("embed_text", chunk["text"]))
            metadatas.append(metadata)

        total_files += 1
        total_chunks += len(chunks)
        print(f"  [ok] {path.name} -> {len(chunks)} chunk(s)")

    if ids:
        embeddings = vector_store.get_embedding_function()(embed_texts)
        collection.upsert(
            ids=ids, embeddings=embeddings, documents=texts, metadatas=metadatas
        )

    if skipped:
        print(f"  [skip] no loader for extension, ignored: {', '.join(skipped)}")

    print(f"  -> {total_files} file(s), {total_chunks} chunk(s) embedded.\n")
    return total_files, total_chunks


def main():
    args = sys.argv[1:]
    reset = "--reset" in args
    extra_dirs = [Path(a) for a in args if a != "--reset"]

    dirs = list(config.DATA_DIRS) + extra_dirs

    collection = vector_store.reset_collection() if reset else vector_store.get_collection()
    if reset:
        print("Collection reset.\n")

    grand_files = grand_chunks = 0
    for d in dirs:
        f, c = ingest_folder(d, collection)
        grand_files += f
        grand_chunks += c

    print(f"Done. {grand_files} file(s), {grand_chunks} chunk(s) total in "
          f"collection '{config.COLLECTION_NAME}' ({collection.count()} chunks stored).")


if __name__ == "__main__":
    main()
