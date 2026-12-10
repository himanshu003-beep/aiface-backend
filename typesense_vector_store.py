"""Typesense-backed search for registered FaceNet embeddings.

MySQL remains the durable employee and attendance database.  This module only
maintains a derived search index that can be rebuilt from MySQL at any time.
"""

import os
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Set

import numpy as np
from dotenv import load_dotenv

try:
    import typesense
except ImportError:  # The rest of the attendance system must still work.
    typesense = None


load_dotenv(Path(__file__).resolve().parent / ".env")


class TypesenseVectorStoreError(RuntimeError):
    """Raised when the optional Typesense vector index cannot be used."""


class TypesenseVectorStore:
    """Primary Typesense vector store for employee and unknown-visitor FaceNet embeddings."""

    def __init__(self) -> None:
        self.mode = "typesense"
        self.host = os.getenv("TYPESENSE_HOST", "127.0.0.1").strip()
        self.port = os.getenv("TYPESENSE_PORT", "8109").strip()
        self.protocol = os.getenv("TYPESENSE_PROTOCOL", "http").strip()
        self.api_key = os.getenv("TYPESENSE_API_KEY", "").strip()
        self.collection = os.getenv(
            "TYPESENSE_COLLECTION", "employee_face_embeddings"
        ).strip()
        self.unknown_collection = os.getenv(
            "TYPESENSE_UNKNOWN_COLLECTION", "unknown_visitor_embeddings"
        ).strip()
        self.timeout_seconds = float(
            os.getenv("TYPESENSE_CONNECTION_TIMEOUT_SECONDS", "2")
        )
        self._client: Any = None
        self._ready = False
        self._ready_collections: Set[str] = set()
        self._synced_unknown_ids: Set[int] = set()
        self._last_error = ""
        self._last_search_engine = "typesense"
        self._lock = threading.Lock()

    @property
    def enabled(self) -> bool:
        return True

    def status(self) -> Dict[str, Any]:
        return {
            "backend": "typesense",
            "primary_engine": "typesense",
            "active_search_engine": "typesense",
            "last_search_engine": self._last_search_engine,
            "in_memory_numpy_removed": True,
            "enabled": True,
            "client_installed": typesense is not None,
            "ready": self._ready,
            "unknown_ready": self.unknown_collection in self._ready_collections,
            "collection": self.collection,
            "unknown_collection": self.unknown_collection,
            "last_error": self._last_error or None,
        }

    def has_unknown_id(self, record_id: int) -> bool:
        return int(record_id) in self._synced_unknown_ids

    def _get_client(self):
        if not self.enabled:
            raise TypesenseVectorStoreError("Typesense vector search is disabled.")
        if typesense is None:
            raise TypesenseVectorStoreError(
                "The typesense Python package is not installed. "
                "Install the project requirements before enabling Typesense."
            )
        if not self.api_key:
            raise TypesenseVectorStoreError("TYPESENSE_API_KEY is missing.")
        if not self.host or not self.port or not self.collection:
            raise TypesenseVectorStoreError("Typesense host, port, or collection is missing.")

        if self._client is None:
            self._client = typesense.Client(
                {
                    "api_key": self.api_key,
                    "nodes": [
                        {
                            "host": self.host,
                            "port": self.port,
                            "protocol": self.protocol,
                        }
                    ],
                    "connection_timeout_seconds": self.timeout_seconds,
                }
            )
        return self._client

    def _collection_schema(self) -> Dict[str, Any]:
        return {
            "name": self.collection,
            "fields": [
                {"name": "emp_id", "type": "string"},
                {"name": "name", "type": "string"},
                {
                    "name": "embedding",
                    "type": "float[]",
                    "num_dim": 512,
                    "vec_dist": "cosine",
                },
            ],
        }

    def _unknown_collection_schema(self) -> Dict[str, Any]:
        return {
            "name": self.unknown_collection,
            "fields": [
                {"name": "record_id", "type": "int64"},
                {"name": "login_time", "type": "string"},
                {
                    "name": "embedding",
                    "type": "float[]",
                    "num_dim": 512,
                    "vec_dist": "cosine",
                },
            ],
        }

    @staticmethod
    def _is_not_found(error: Exception) -> bool:
        return getattr(error, "http_status", None) == 404 or "404" in str(error)

    @staticmethod
    def _as_face_vector(embedding: Any) -> np.ndarray:
        vector = np.asarray(embedding, dtype=np.float32).flatten()
        if vector.shape != (512,) or not np.isfinite(vector).all():
            raise TypesenseVectorStoreError(
                "Typesense requires one finite 512-value FaceNet embedding."
            )
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            raise TypesenseVectorStoreError("Face embedding cannot be all zeroes.")
        return vector / norm

    def _ensure_named_collection(
        self, collection_name: str, schema_def: Dict[str, Any]
    ) -> None:
        if collection_name in self._ready_collections:
            if collection_name == self.collection:
                self._ready = True
            return

        with self._lock:
            if collection_name in self._ready_collections:
                if collection_name == self.collection:
                    self._ready = True
                return
            try:
                client = self._get_client()
                collection = client.collections[collection_name]
                try:
                    schema = collection.retrieve()
                except Exception as error:
                    if not self._is_not_found(error):
                        raise
                    schema = client.collections.create(schema_def)

                embedding_field = next(
                    (
                        field
                        for field in schema.get("fields", [])
                        if field.get("name") == "embedding"
                    ),
                    None,
                )
                if (
                    embedding_field is None
                    or embedding_field.get("type") != "float[]"
                    or int(embedding_field.get("num_dim", 0)) != 512
                ):
                    raise TypesenseVectorStoreError(
                        f"Collection '{collection_name}' does not contain a 512-value embedding field."
                    )
                self._ready_collections.add(collection_name)
                if collection_name == self.collection:
                    self._ready = True
                self._last_error = ""
            except Exception as error:
                self._ready_collections.discard(collection_name)
                if collection_name == self.collection:
                    self._ready = False
                self._last_error = str(error)
                if isinstance(error, TypesenseVectorStoreError):
                    raise
                raise TypesenseVectorStoreError(
                    f"Typesense collection setup failed: {error}"
                ) from error

    def ensure_collection(self) -> None:
        self._ensure_named_collection(self.collection, self._collection_schema())

    def ensure_unknown_collection(self) -> None:
        if self._ready and self.collection not in self._ready_collections:
            self._ready_collections.add(self.collection)
        self._ensure_named_collection(
            self.unknown_collection, self._unknown_collection_schema()
        )

    def _search_vector_hits(
        self, collection_name: str, incoming_embedding: Any, k: int
    ) -> list:
        vector = self._as_face_vector(incoming_embedding)
        vector_text = ",".join(f"{float(value):.8f}" for value in vector)
        search_parameters = {
            "collection": collection_name,
            "q": "*",
            "query_by": "embedding",
            "vector_query": f"embedding:([{vector_text}], k:{int(k)})",
            "per_page": int(k),
            "exclude_fields": "embedding",
        }
        try:
            # 512-dim vector_query exceeds Typesense's 4000-char GET query limit,
            # so dispatch via POST /multi_search.
            multi_result = self._get_client().multi_search.perform(
                {"searches": [search_parameters]}, {}
            )
            results = multi_result.get("results") or []
            result = results[0] if results else {}
            if result.get("error"):
                raise TypesenseVectorStoreError(str(result["error"]))
            self._last_error = ""
            self._last_search_engine = "typesense"
            return list(result.get("hits") or [])
        except Exception as error:
            self._last_error = str(error)
            self._ready_collections.discard(collection_name)
            if collection_name == self.collection:
                self._ready = False
            raise TypesenseVectorStoreError(
                f"Typesense vector search failed: {error}"
            ) from error

    def upsert_employee_embeddings(
        self, emp_id: str, name: str, embeddings: Iterable[Any]
    ) -> int:
        self.ensure_collection()
        try:
            documents = self._get_client().collections[self.collection].documents
            indexed = 0
            for index, embedding in enumerate(embeddings):
                vector = self._as_face_vector(embedding)
                documents.upsert(
                    {
                        "id": f"{emp_id}__{index}",
                        "emp_id": emp_id,
                        "name": name,
                        "embedding": vector.tolist(),
                    }
                )
                indexed += 1
            self._last_error = ""
            return indexed
        except Exception as error:
            self._last_error = str(error)
            if isinstance(error, TypesenseVectorStoreError):
                raise
            raise TypesenseVectorStoreError(
                f"Could not index employee {emp_id} in Typesense: {error}"
            ) from error

    def delete_employee_embeddings(self, emp_id: str) -> None:
        self.ensure_collection()
        try:
            self._get_client().collections[self.collection].documents.delete(
                {"filter_by": f"emp_id:={emp_id}"}
            )
            self._last_error = ""
        except Exception as error:
            self._last_error = str(error)
            raise TypesenseVectorStoreError(
                f"Could not remove employee {emp_id} from Typesense: {error}"
            ) from error

    def search_best_employee_embedding(
        self, incoming_embedding: Any, active_employee_ids: Set[str]
    ) -> Optional[Dict[str, Any]]:
        """Return the best still-active employee match using Typesense cosine search."""
        self.ensure_collection()
        k = min(250, max(20, len(active_employee_ids) * 6))
        for hit in self._search_vector_hits(self.collection, incoming_embedding, k):
            document = hit.get("document") or {}
            emp_id = str(document.get("emp_id", ""))
            if emp_id not in active_employee_ids:
                continue
            distance = float(hit.get("vector_distance"))
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            return {
                "emp_id": emp_id,
                "name": str(document.get("name", "")),
                "similarity": similarity,
                "distance": distance,
            }
        return None

    def sync_registered_users(self, users: Dict[str, Dict[str, Any]]) -> int:
        self.ensure_collection()
        total = 0
        for emp_id, user in users.items():
            total += self.upsert_employee_embeddings(
                emp_id,
                str(user.get("name", "")),
                user.get("embeddings", []),
            )
        return total

    def upsert_unknown_visitor_embedding(
        self, record_id: int, login_time: str, embedding: Any
    ) -> None:
        self.ensure_unknown_collection()
        try:
            vector = self._as_face_vector(embedding)
            self._get_client().collections[self.unknown_collection].documents.upsert(
                {
                    "id": str(int(record_id)),
                    "record_id": int(record_id),
                    "login_time": str(login_time),
                    "embedding": vector.tolist(),
                }
            )
            self._synced_unknown_ids.add(int(record_id))
            self._last_error = ""
        except Exception as error:
            self._last_error = str(error)
            if isinstance(error, TypesenseVectorStoreError):
                raise
            raise TypesenseVectorStoreError(
                f"Could not index unknown visitor {record_id} in Typesense: {error}"
            ) from error

    def delete_unknown_visitor_embedding(self, record_id: int) -> None:
        self.ensure_unknown_collection()
        try:
            self._get_client().collections[self.unknown_collection].documents[
                str(int(record_id))
            ].delete()
            self._synced_unknown_ids.discard(int(record_id))
            self._last_error = ""
        except Exception as error:
            if self._is_not_found(error):
                self._synced_unknown_ids.discard(int(record_id))
                return
            self._last_error = str(error)
            raise TypesenseVectorStoreError(
                f"Could not delete unknown visitor {record_id} from Typesense: {error}"
            ) from error

    def clear_unknown_visitor_embeddings(self) -> None:
        self.ensure_unknown_collection()
        try:
            self._get_client().collections[self.unknown_collection].documents.delete(
                {"filter_by": "record_id:>0"}
            )
            self._synced_unknown_ids.clear()
            self._last_error = ""
        except Exception as error:
            self._last_error = str(error)
            raise TypesenseVectorStoreError(
                f"Could not clear unknown visitors in Typesense: {error}"
            ) from error

    def search_best_unknown_embedding(
        self, incoming_embedding: Any, active_record_ids: Set[int]
    ) -> Optional[Dict[str, Any]]:
        """Return the best active unknown-visitor match from Typesense."""
        if not active_record_ids:
            return None
        self.ensure_unknown_collection()
        k = min(50, max(10, len(active_record_ids) * 2))
        for hit in self._search_vector_hits(
            self.unknown_collection, incoming_embedding, k
        ):
            document = hit.get("document") or {}
            try:
                rec_id = int(document.get("record_id"))
            except (TypeError, ValueError):
                continue
            if rec_id not in active_record_ids:
                continue
            distance = float(hit.get("vector_distance"))
            similarity = max(-1.0, min(1.0, 1.0 - distance))
            return {
                "record_id": rec_id,
                "similarity": similarity,
                "distance": distance,
            }
        return None


TYPESENSE_VECTOR_STORE = TypesenseVectorStore()
