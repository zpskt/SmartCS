"""后台任务模块单元测试。"""
from __future__ import annotations

from worker.tasks import TaskQueue, ingest_document_task


def test_task_queue_submit_and_result():
    queue = TaskQueue(max_workers=2)
    box: list[int] = []

    def compute(x: int) -> int:
        box.append(x)
        return x * 2

    future = queue.submit(compute, 21)
    assert future.result(timeout=5) == 42
    assert box == [21]
    assert queue.pending_count() == 0
    queue.shutdown()


def test_ingest_document_task(rag_service, settings):
    doc = ingest_document_task(
        rag_service,
        title="后台任务手册",
        doc_type="manual",
        content="第一章\n\n排水系统检修步骤。",
    )
    assert doc.status == "ready"
    assert doc.chunk_count >= 1
