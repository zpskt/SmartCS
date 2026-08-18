"""向量库抽象。

- VectorStore:协议(upsert/search/delete/clear);
- InMemoryVectorStore:numpy 余弦相似度内存实现,离线测试/开发默认;
- 生产可替换为 Qdrant / Milvus 适配器(实现同一协议)。
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np


@dataclass
class VectorRecord:
    id: str
    vector: list[float]
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class ScoredRecord:
    id: str
    score: float
    payload: dict[str, Any] = field(default_factory=dict)


class VectorStore(Protocol):
    def upsert(self, vectors: list[VectorRecord]) -> None: ...

    def search(self, vector: list[float], top_k: int = 5, filter: dict[str, Any] | None = None) -> list[ScoredRecord]: ...

    def delete_by_ids(self, ids: list[str]) -> None: ...

    def clear(self) -> None: ...


class InMemoryVectorStore:
    def __init__(self) -> None:
        self._records: dict[str, VectorRecord] = {}
        self._lock = threading.RLock()

    def upsert(self, vectors: list[VectorRecord]) -> None:
        with self._lock:
            for vec in vectors:
                self._records[vec.id] = vec

    def _matches(self, payload: dict[str, Any], filter: dict[str, Any] | None) -> bool:
        if not filter:
            return True
        for key, value in filter.items():
            if key not in payload:
                return False
            if isinstance(value, (list, tuple, set)):
                if payload[key] not in value:
                    return False
            elif payload[key] != value:
                return False
        return True

    def search(self, vector: list[float], top_k: int = 5, filter: dict[str, Any] | None = None) -> list[ScoredRecord]:
        with self._lock:
            query = np.asarray(vector, dtype=np.float64)
            results: list[ScoredRecord] = []
            for rec in self._records.values():
                if not self._matches(rec.payload, filter):
                    continue
                doc = np.asarray(rec.vector, dtype=np.float64)
                norm = np.linalg.norm(doc)
                if norm == 0:
                    continue
                score = float(np.dot(query, doc) / (np.linalg.norm(query) * norm) if np.linalg.norm(query) else 0.0)
                results.append(ScoredRecord(id=rec.id, score=score, payload=dict(rec.payload)))
            results.sort(key=lambda r: r.score, reverse=True)
            return results[:top_k]

    def delete_by_ids(self, ids: list[str]) -> None:
        with self._lock:
            for rid in ids:
                self._records.pop(rid, None)

    def clear(self) -> None:
        with self._lock:
            self._records.clear()
