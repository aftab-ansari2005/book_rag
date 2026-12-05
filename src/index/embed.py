"""Dense embedding wrapper with SQLite disk cache keyed by sha256(text) (Step 6.1)."""

from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from loguru import logger
from sentence_transformers import SentenceTransformer

from src.config import settings

BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class EmbeddingCache:
    """SQLite cache storing normalized float32 embedding vectors by (model, sha256)."""

    def __init__(self, cache_path: Optional[Path] = None) -> None:
        self.cache_path = Path(cache_path or (settings.db_dir / "embed_cache.sqlite"))
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.cache_path))
        self.conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embeddings (
                model_name TEXT NOT NULL,
                text_hash  TEXT NOT NULL,
                dim        INTEGER NOT NULL,
                vector     BLOB NOT NULL,
                PRIMARY KEY (model_name, text_hash)
            )
            """
        )
        self.conn.commit()

    def close(self) -> None:
        self.conn.close()

    def get_many(self, model_name: str, hashes: Sequence[str]) -> Dict[str, np.ndarray]:
        if not hashes:
            return {}
        found: Dict[str, np.ndarray] = {}
        batch_size = 500
        for start in range(0, len(hashes), batch_size):
            batch = hashes[start : start + batch_size]
            placeholders = ",".join("?" for _ in batch)
            rows = self.conn.execute(
                f"""
                SELECT text_hash, dim, vector FROM embeddings
                WHERE model_name = ? AND text_hash IN ({placeholders})
                """,
                (model_name, *batch),
            ).fetchall()
            for text_hash, dim, blob in rows:
                found[text_hash] = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
        return found

    def put_many(
        self, model_name: str, items: Sequence[tuple[str, np.ndarray]]
    ) -> None:
        if not items:
            return
        with self.conn:
            self.conn.executemany(
                """
                INSERT OR REPLACE INTO embeddings (model_name, text_hash, dim, vector)
                VALUES (?, ?, ?, ?)
                """,
                [
                    (model_name, h, int(vec.shape[0]), vec.astype(np.float32).tobytes())
                    for h, vec in items
                ],
            )


class Embedder:
    """Lazy-loading SentenceTransformer embedder with BGE query prefix & disk cache."""

    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[str] = None,
        cache_path: Optional[Path] = None,
    ) -> None:
        self.model_name = model_name or settings.embed_model
        self.device = device or settings.device
        self._model: Optional[SentenceTransformer] = None
        self.cache = EmbeddingCache(cache_path)

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            logger.info("Loading embedding model '{}' on device='{}'", self.model_name, self.device)
            try:
                self._model = SentenceTransformer(
                    self.model_name, device=self.device, local_files_only=True
                )
            except Exception:
                self._model = SentenceTransformer(self.model_name, device=self.device)
        return self._model

    def close(self) -> None:
        self.cache.close()

    def encode_documents(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        show_progress: bool = True,
        checkpoint_size: int = 512,
    ) -> np.ndarray:
        """Encode document passages/sentences with incremental sha256 disk caching."""
        if not texts:
            return np.empty((0, settings.embed_dim), dtype=np.float32)

        hashes = [_text_sha256(t) for t in texts]
        cached = self.cache.get_many(self.model_name, list(set(hashes)))

        missing_indices: List[int] = []
        missing_texts: List[str] = []
        seen_missing: Dict[str, int] = {}

        for idx, (txt, h) in enumerate(zip(texts, hashes)):
            if h not in cached and h not in seen_missing:
                seen_missing[h] = len(missing_texts)
                missing_indices.append(idx)
                missing_texts.append(txt)

        if missing_texts:
            logger.info(
                "Encoding {} uncached texts ({} cache hits)",
                len(missing_texts),
                len(texts) - len(missing_texts),
            )
            for start in range(0, len(missing_texts), checkpoint_size):
                end = min(start + checkpoint_size, len(missing_texts))
                sub_texts = missing_texts[start:end]
                sub_indices = missing_indices[start:end]
                new_vecs = self.model.encode(
                    sub_texts,
                    batch_size=batch_size,
                    normalize_embeddings=True,
                    show_progress_bar=show_progress,
                    convert_to_numpy=True,
                )
                to_store = []
                for h_idx, orig_idx in enumerate(sub_indices):
                    vec = np.asarray(new_vecs[h_idx], dtype=np.float32)
                    h = hashes[orig_idx]
                    cached[h] = vec
                    to_store.append((h, vec))
                self.cache.put_many(self.model_name, to_store)

        return np.vstack([cached[h] for h in hashes]).astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        """Encode a search query, prepending the BGE instruction prefix if applicable."""
        q_text = query.strip()
        if "bge" in self.model_name.lower():
            q_text = BGE_QUERY_PREFIX + q_text
        vec = self.model.encode(
            [q_text],
            batch_size=1,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True,
        )[0]
        return np.asarray(vec, dtype=np.float32)
