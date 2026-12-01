"""
RAG (Retrieval-Augmented Generation) system.
Indexes local documents into ChromaDB with sentence-transformer embeddings
for semantic search over your codebase, notes, and docs.
"""

import hashlib
import os
from pathlib import Path
from typing import Optional

from rich.console import Console

console = Console()

# Lazy-loaded globals
_client = None
_collection = None
_embed_model = None

CHROMA_DIR = Path.home() / ".cache" / "arwen" / "chromadb"
COLLECTION_NAME = "local_docs"

# File types to index by default
DEFAULT_EXTENSIONS = {
    ".py", ".js", ".ts", ".jsx", ".tsx", ".go", ".rs", ".c", ".cpp", ".h",
    ".java", ".kt", ".swift", ".rb", ".php", ".sh", ".bash", ".fish",
    ".md", ".txt", ".rst", ".org", ".adoc",
    ".json", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".html", ".css", ".scss",
    ".sql", ".r", ".R", ".jl", ".lua", ".zig", ".nim",
    ".dockerfile", ".makefile",
}

# Skip these directories
SKIP_DIRS = {
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv",
    "env", ".env", "dist", "build", ".next", ".cache", "target",
    ".idea", ".vscode", "vendor", "chromadb",
}

CHUNK_SIZE = 1000  # characters per chunk
CHUNK_OVERLAP = 200


def _get_embed_model():
    """Lazy-load the embedding model."""
    global _embed_model
    if _embed_model is None:
        console.print("[dim]Loading embedding model (first time only)...[/dim]")
        from sentence_transformers import SentenceTransformer
        _embed_model = SentenceTransformer("all-MiniLM-L6-v2")
        console.print("[dim]Embedding model ready.[/dim]")
    return _embed_model


def _get_collection():
    """Lazy-load ChromaDB client and collection."""
    global _client, _collection
    if _collection is None:
        import chromadb

        CHROMA_DIR.mkdir(parents=True, exist_ok=True)
        _client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        _collection = _client.get_or_create_collection(
            name=COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
    return _collection


def _chunk_text(text: str, source: str) -> list[dict]:
    """Split text into overlapping chunks with metadata."""
    chunks = []
    # For code files, try to split on function/class boundaries first
    if source.endswith((".py", ".js", ".ts", ".go", ".rs", ".java")):
        lines = text.split("\n")
        current_chunk = []
        current_len = 0

        for line in lines:
            current_chunk.append(line)
            current_len += len(line) + 1

            if current_len >= CHUNK_SIZE:
                chunk_text = "\n".join(current_chunk)
                chunks.append({
                    "text": chunk_text,
                    "source": source,
                    "chunk_id": f"{source}::{len(chunks)}",
                })
                # Keep overlap
                overlap_lines = []
                overlap_len = 0
                for l in reversed(current_chunk):
                    if overlap_len + len(l) > CHUNK_OVERLAP:
                        break
                    overlap_lines.insert(0, l)
                    overlap_len += len(l) + 1
                current_chunk = overlap_lines
                current_len = overlap_len

        if current_chunk:
            chunks.append({
                "text": "\n".join(current_chunk),
                "source": source,
                "chunk_id": f"{source}::{len(chunks)}",
            })
    else:
        # Simple character-based chunking for non-code
        for i in range(0, len(text), CHUNK_SIZE - CHUNK_OVERLAP):
            chunk = text[i:i + CHUNK_SIZE]
            if chunk.strip():
                chunks.append({
                    "text": chunk,
                    "source": source,
                    "chunk_id": f"{source}::{i}",
                })

    return chunks


def rag_index(path: str, file_types: str = "") -> str:
    """Index a directory of documents for semantic search."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        return f"Error: Path not found: {p}"

    # Parse file types
    if file_types:
        extensions = {"." + ext.strip().lstrip(".") for ext in file_types.split(",")}
    else:
        extensions = DEFAULT_EXTENSIONS

    # Collect files
    files = []
    if p.is_file():
        files = [p]
    else:
        for root, dirs, filenames in os.walk(p):
            # Skip hidden and build directories
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS and not d.startswith(".")]
            for fname in filenames:
                fp = Path(root) / fname
                if fp.suffix.lower() in extensions:
                    files.append(fp)

    if not files:
        return f"No indexable files found in {p}"

    console.print(f"[dim]Found {len(files)} files to index...[/dim]")

    model = _get_embed_model()
    collection = _get_collection()

    all_chunks = []
    for fp in files:
        try:
            text = fp.read_text(errors="replace")
            if not text.strip():
                continue
            # Skip very large files
            if len(text) > 200000:
                text = text[:200000]
            chunks = _chunk_text(text, str(fp))
            all_chunks.extend(chunks)
        except Exception:
            continue

    if not all_chunks:
        return "No content to index."

    console.print(f"[dim]Embedding {len(all_chunks)} chunks...[/dim]")

    # Batch embed and upsert
    batch_size = 64
    total_indexed = 0
    for i in range(0, len(all_chunks), batch_size):
        batch = all_chunks[i:i + batch_size]
        texts = [c["text"] for c in batch]
        ids = [hashlib.md5(c["chunk_id"].encode()).hexdigest() for c in batch]
        metadatas = [{"source": c["source"], "chunk_id": c["chunk_id"]} for c in batch]

        embeddings = model.encode(texts, show_progress_bar=False).tolist()

        collection.upsert(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        total_indexed += len(batch)

    return f"Indexed {total_indexed} chunks from {len(files)} files in {p}"


def rag_search(query: str, n_results: int = 5) -> str:
    """Search indexed documents semantically."""
    collection = _get_collection()
    if collection.count() == 0:
        return "No documents indexed yet. Use rag_index to index a directory first."

    model = _get_embed_model()
    query_embedding = model.encode([query], show_progress_bar=False).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=min(n_results, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    if not results["documents"] or not results["documents"][0]:
        return "No relevant results found."

    output = []
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        similarity = 1 - dist  # cosine distance to similarity
        source = meta.get("source", "unknown")
        output.append(
            f"--- [{source}] (relevance: {similarity:.2f}) ---\n{doc}"
        )

    return "\n\n".join(output)


def rag_clear() -> str:
    """Clear all indexed documents."""
    global _collection
    if _client is not None and _collection is not None:
        _client.delete_collection(COLLECTION_NAME)
        _collection = None
    return "Index cleared."
