from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.agent.nodes import AgentNodes
from app.agent.state import AgentState


def build_retrieval_graph(nodes: AgentNodes):
    graph = StateGraph(AgentState)
    graph.add_node("retrieve", nodes.retrieve_docs)
    graph.add_node("grade", nodes.grade_docs)
    graph.add_node("rewrite", nodes.rewrite_query)

    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges(
        "grade",
        nodes.should_rewrite,
        {
            "retry": "rewrite",
            "answerable": END,
        },
    )
    graph.add_edge("rewrite", "retrieve")

    return graph.compile()
