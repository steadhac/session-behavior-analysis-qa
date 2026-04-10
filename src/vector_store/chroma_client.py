"""
ChromaDB vector store for session embeddings.

Supports upsert, similarity search, label-filtered retrieval, and deletion.
Using an ephemeral in-memory client by default so tests run without
filesystem side effects; pass persist_dir for production use.
"""

from typing import Optional
import chromadb

from .embedder import session_to_text


class SessionVectorStore:
    """
    Manages a ChromaDB collection of session embeddings.

    Each session is stored as a document (natural-language text), with
    metadata fields for efficient label-based filtering.
    """

    def __init__(
        self,
        collection_name: str = "sessions",
        persist_dir: Optional[str] = None,
        embedding_function=None,
    ):
        if persist_dir:
            self._client = chromadb.PersistentClient(path=persist_dir)
        else:
            self._client = chromadb.EphemeralClient()

        kwargs = {"name": collection_name, "metadata": {"hnsw:space": "cosine"}}
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function

        self._collection = self._client.get_or_create_collection(**kwargs)

    def upsert(self, sessions: list) -> int:
        """
        Insert or update session embeddings.

        Returns the number of sessions upserted.
        Idempotent: re-upserting the same session_id overwrites the existing entry.
        """
        if not sessions:
            return 0

        ids = [s["session_id"] for s in sessions]
        documents = [session_to_text(s) for s in sessions]
        metadatas = [
            {
                "user_id": str(s.get("user_id", "")),
                "role": str(s.get("role", "")),
                "label": str(s.get("label", "unknown")),
                "privilege_escalations": int(s.get("privilege_escalations", 0)),
                "failed_auth_attempts": int(s.get("failed_auth_attempts", 0)),
                "bytes_transferred": int(s.get("bytes_transferred", 0)),
            }
            for s in sessions
        ]

        self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(ids)

    def query_similar(self, session: dict, n_results: int = 5) -> list:
        """
        Return the n most semantically similar sessions to the query session.

        Each result dict contains: id, distance (cosine; lower = more similar), metadata.
        """
        total = self._collection.count()
        if total == 0:
            return []

        n = min(n_results, total)
        text = session_to_text(session)
        results = self._collection.query(query_texts=[text], n_results=n)

        return [
            {
                "id": doc_id,
                "distance": dist,
                "metadata": meta,
            }
            for doc_id, dist, meta in zip(
                results["ids"][0],
                results["distances"][0],
                results["metadatas"][0],
            )
        ]

    def count(self) -> int:
        """Return total number of stored session embeddings."""
        return self._collection.count()

    def delete(self, session_ids: list) -> None:
        """Remove sessions by ID."""
        if session_ids:
            self._collection.delete(ids=session_ids)

    def get_by_label(self, label: str) -> list:
        """
        Retrieve all sessions with the given label.

        Returns list of dicts with 'id' and 'metadata' keys.
        """
        results = self._collection.get(where={"label": label})
        return [
            {"id": doc_id, "metadata": meta}
            for doc_id, meta in zip(results["ids"], results["metadatas"])
        ]

    def get_by_ids(self, session_ids: list) -> list:
        """Retrieve sessions by explicit ID list."""
        results = self._collection.get(ids=session_ids)
        return [
            {"id": doc_id, "document": doc, "metadata": meta}
            for doc_id, doc, meta in zip(
                results["ids"], results["documents"], results["metadatas"]
            )
        ]
