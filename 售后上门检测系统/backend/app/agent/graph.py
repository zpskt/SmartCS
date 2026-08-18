"""LangGraph 图编排:组装节点与条件边。

流转:
START -> parse_input -> check_info
check_info --信息不足--> ask_user --> format_output --> END
check_info --信息充分--> retrieve_kb --> generate_report --> format_output --> END
"""
from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import NodeContext, create_nodes
from app.agent.state import DiagnosisState

NODE_PARSE = "parse_input"
NODE_CHECK = "check_info"
NODE_ASK = "ask_user"
NODE_RETRIEVE = "retrieve_kb"
NODE_GENERATE = "generate_report"
NODE_FORMAT = "format_output"


def _route_after_check(state: dict) -> str:
    return NODE_ASK if state.get("missing_info") else NODE_RETRIEVE


def build_diagnosis_graph(ctx: NodeContext):
    """构建并编译诊断图;ctx 决定节点依赖(测试可注入 Mock)。"""
    nodes = create_nodes(ctx)
    builder = StateGraph(DiagnosisState)
    builder.add_node(NODE_PARSE, nodes[NODE_PARSE])
    builder.add_node(NODE_CHECK, nodes[NODE_CHECK])
    builder.add_node(NODE_ASK, nodes[NODE_ASK])
    builder.add_node(NODE_RETRIEVE, nodes[NODE_RETRIEVE])
    builder.add_node(NODE_GENERATE, nodes[NODE_GENERATE])
    builder.add_node(NODE_FORMAT, nodes[NODE_FORMAT])

    builder.add_edge(START, NODE_PARSE)
    builder.add_edge(NODE_PARSE, NODE_CHECK)
    builder.add_conditional_edges(
        NODE_CHECK,
        _route_after_check,
        {NODE_ASK: NODE_ASK, NODE_RETRIEVE: NODE_RETRIEVE},
    )
    builder.add_edge(NODE_ASK, NODE_FORMAT)
    builder.add_edge(NODE_RETRIEVE, NODE_GENERATE)
    builder.add_edge(NODE_GENERATE, NODE_FORMAT)
    builder.add_edge(NODE_FORMAT, END)
    return builder.compile()
