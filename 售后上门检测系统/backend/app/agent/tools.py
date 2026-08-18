"""Agent 工具:封装可被节点调用的原子能力(检索知识库等)。"""
from __future__ import annotations

from app.core.logging import get_logger

logger = get_logger(__name__)


def search_kb(
    rag_service,
    *,
    query: str,
    fault_code: str | None = None,
    brand: str | None = None,
    model: str | None = None,
    top_k: int | None = None,
) -> list[dict]:
    """检索知识库,返回可序列化的命中列表(带来源信息,便于溯源)。"""
    try:
        hits = rag_service.search(
            query=query or fault_code or "",
            fault_code=fault_code,
            brand=brand,
            model=model,
            top_k=top_k,
        )
    except Exception as exc:  # 检索失败不阻断诊断,降级为空上下文
        logger.error("知识库检索失败: %s", exc)
        return []
    return [dict(h) for h in hits]
