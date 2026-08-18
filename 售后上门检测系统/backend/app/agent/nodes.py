"""LangGraph 节点实现。

每个节点是 (state: DiagnosisState) -> dict 的纯函数(依赖通过 NodeContext 注入),
可脱离 LangGraph 单独测试。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from logging import Logger

from app.agent.prompts import render_system_prompt, render_user_prompt
from app.agent.tools import search_kb
from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.integrations.llm import LLMClient, LLMMessage

REPORT_DEFAULT_KEYS = {
    "fault_summary": "",
    "fault_code": None,
    "possible_causes": [],
    "steps": [],
    "parts": [],
    "references": [],
    "questions": [],
    "confidence": "unknown",
    "disclaimer": "以上建议由 AI 生成,请结合现场情况判断",
}


@dataclass
class NodeContext:
    """节点依赖容器:所有外部能力集中注入,便于测试替换。"""

    rag_service: object
    llm: LLMClient
    settings: Settings
    logger: Logger = field(default=None)  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.logger is None:
            from app.core.logging import get_logger

            self.logger = get_logger(__name__)


def create_nodes(ctx: NodeContext) -> dict[str, object]:
    """创建全部节点,返回 {node_name: callable},供 LangGraph 与单测共用。"""
    log = ctx.logger

    def parse_input(state: dict) -> dict:
        """归一化 OCR / 识别结果,提取故障码。"""
        ocr_result = state.get("ocr_result") or {}
        recognition = state.get("recognition") or {}
        fault_code = (ocr_result or {}).get("fault_code") or state.get("fault_code")
        update = {"fault_code": fault_code}
        if ocr_result != state.get("ocr_result"):
            update["ocr_result"] = ocr_result
        if recognition != state.get("recognition"):
            update["recognition"] = recognition
        return update

    def check_info(state: dict) -> dict:
        """判断诊断所需信息是否充分,产出 missing_info(空则信息充分)。"""
        missing: list[str] = []
        fault_code = state.get("fault_code")
        recognition = state.get("recognition") or {}
        user_input = (state.get("user_input") or "").strip()
        if not fault_code and not recognition.get("model") and not user_input:
            missing.append("请提供设备型号或故障码,或描述故障现象")
        return {"missing_info": missing}

    def ask_user(state: dict) -> dict:
        """信息不足时,生成带追问问题的报告。"""
        missing = state.get("missing_info") or []
        report = {
            "fault_summary": "",
            "fault_code": state.get("fault_code"),
            "possible_causes": [],
            "steps": [],
            "parts": [],
            "references": [],
            "questions": missing or ["请补充更多故障信息"],
            "confidence": "unknown",
            "disclaimer": "信息不足,请补充信息后重新诊断",
        }
        log.info("诊断信息不足,生成追问: %s", missing)
        return {"report": report}

    def retrieve_kb(state: dict) -> dict:
        """根据识别结果与用户描述检索知识库。"""
        recognition = state.get("recognition") or {}
        hits = search_kb(
            ctx.rag_service,
            query=(state.get("user_input") or "").strip() or state.get("fault_code") or "",
            fault_code=state.get("fault_code"),
            brand=recognition.get("brand"),
            model=recognition.get("model"),
            top_k=ctx.settings.kb_top_k,
        )
        log.info("知识库检索命中 %d 条", len(hits))
        return {"kb_contexts": hits}

    async def generate_report(state: dict) -> dict:
        """调用大模型生成结构化报告(JSON)。"""
        messages = [
            LLMMessage(role="system", content=render_system_prompt()),
            LLMMessage(role="user", content=render_user_prompt(state)),
        ]
        try:
            raw = await ctx.llm.chat(messages, json_mode=True, temperature=0.2)
            report = json.loads(raw)
        except json.JSONDecodeError as exc:
            log.error("大模型输出非 JSON: %s", raw[:500] if isinstance(raw, str) else raw)
            raise ExternalServiceError("诊断结果解析失败") from exc
        except Exception as exc:
            log.error("大模型调用失败: %s", exc)
            raise ExternalServiceError("大模型服务调用失败") from exc
        if not isinstance(report, dict):
            raise ExternalServiceError("诊断结果格式异常")
        return {"report": report}

    def format_output(state: dict) -> dict:
        """规范化报告结构,补全缺失字段,保证下游契约稳定。"""
        report = dict(REPORT_DEFAULT_KEYS)
        report.update(state.get("report") or {})
        for key in ("possible_causes", "steps", "parts", "references", "questions"):
            if not isinstance(report.get(key), list):
                report[key] = []
        return {"report": report}

    return {
        "parse_input": parse_input,
        "check_info": check_info,
        "ask_user": ask_user,
        "retrieve_kb": retrieve_kb,
        "generate_report": generate_report,
        "format_output": format_output,
    }
