"""轻量后台任务:同步任务在独立线程池执行,避免阻塞请求线程。

生产环境可平滑替换为 Celery / Dramatiq / RQ(保持相同任务函数签名)。
"""
from __future__ import annotations

import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any, Callable


class TaskQueue:
    """线程池任务队列,支持提交与优雅关闭。"""

    def __init__(self, max_workers: int = 4) -> None:
        self._executor = ThreadPoolExecutor(
            max_workers=max_workers, thread_name_prefix="fs-agent-worker"
        )
        self._lock = threading.Lock()
        self._futures: list[Future] = []

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future:
        future = self._executor.submit(fn, *args, **kwargs)
        with self._lock:
            self._futures.append(future)
        return future

    def pending_count(self) -> int:
        with self._lock:
            return sum(1 for f in self._futures if not f.done())

    def shutdown(self, wait: bool = True) -> None:
        self._executor.shutdown(wait=wait)


def ingest_document_task(
    rag_service,
    *,
    title: str,
    doc_type: str,
    content: str,
    brand: str | None = None,
    model: str | None = None,
):
    """后台入库任务:包装 RAGService.ingest_document,便于队列调用。"""
    return rag_service.ingest_document(
        title=title, doc_type=doc_type, content=content, brand=brand, model=model
    )
