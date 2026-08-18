"""Prompt 模板:系统指令与用户消息渲染,集中管理便于调优与回归。"""
from __future__ import annotations

import json

SYSTEM_PROMPT = """你是资深家电售后维修专家。请基于以下信息给出维修方案:
1. 现场图片识别结果:{recognition}
2. OCR 报错码:{ocr_result}
3. 知识库检索片段(带来源):{kb_contexts}
4. 工程师描述:{user_input}

要求:
- 仅基于知识库内容推理,知识库无法覆盖时明确说明;
- 输出 JSON,字段:fault_summary, fault_code, possible_causes(按概率排序), steps, parts, references, questions, confidence, disclaimer;
- steps 需具体可执行,涉及安全操作时给出警告;
- 若信息不足,请在 questions 中给出需要工程师补充的问题。"""


def render_system_prompt() -> str:
    return SYSTEM_PROMPT


def render_user_prompt(state: dict) -> str:
    """将当前状态渲染为 user 消息,保证上下文完整、可排查。"""
    payload = {
        "recognition": state.get("recognition"),
        "ocr_result": state.get("ocr_result"),
        "kb_contexts": state.get("kb_contexts", []),
        "user_input": state.get("user_input") or "(无)",
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def report_to_text(report: dict) -> str:
    """把结构化报告转换为可读文本(用于对话回复)。"""
    lines = [
        f"故障概述:{report.get('fault_summary') or '未知'}",
    ]
    if report.get("fault_code"):
        lines.append(f"故障码:{report['fault_code']}")
    if report.get("possible_causes"):
        lines.append("可能原因:")
        for c in report["possible_causes"]:
            prob = f"[{c.get('probability')}] " if c.get("probability") else ""
            evidence = f" ({c.get('evidence')})" if c.get("evidence") else ""
            lines.append(f"  - {prob}{c.get('cause')}{evidence}")
    if report.get("steps"):
        lines.append("排查步骤:")
        for s in report["steps"]:
            note = f" ({s.get('note')})" if s.get("note") else ""
            lines.append(f"  {s.get('step')}. {s.get('action')}{note}")
    if report.get("questions"):
        lines.append("需要进一步确认:")
        for q in report["questions"]:
            lines.append(f"  ? {q}")
    if report.get("parts"):
        lines.append("可能涉及零件:")
        for p in report["parts"]:
            code = f" ({p.get('code')})" if p.get("code") else ""
            lines.append(f"  - {p.get('name')}{code}")
    return "\n".join(lines)
