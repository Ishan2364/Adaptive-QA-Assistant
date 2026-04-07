from typing import List

from langgraph.graph import END, START, StateGraph

from src.nodes.generate_node import generate_node
from src.nodes.rag_node import rag_node
from src.nodes.router_node import router_node
from src.nodes.serp_node import serp_node
from src.state import AgentState


# ── Conditional edge function ───────────────────────────────────────────────
def route_to_tools(state: AgentState) -> List[str]:
    """Reads the router decision and directs graph traffic to appropriate nodes.

    Returns a list so LangGraph can fan-out to multiple nodes in parallel
    when the route is 'mixed'.
    """
    route = state["route"]

    if route == "debales":
        return ["rag_node"]              # Debales-only → RAG
    elif route == "general":
        return ["serp_node"]             # General knowledge → Web search
    elif route == "mixed":
        return ["rag_node", "serp_node"] # Needs both → parallel fan-out
    else:                                # "unknown"
        return ["generate_node"]         # Bypass tools, trigger fallback


# ── Build the StateGraph ────────────────────────────────────────────────────
_builder = StateGraph(AgentState)

# Register nodes
_builder.add_node("router",        router_node)
_builder.add_node("rag_node",      rag_node)
_builder.add_node("serp_node",     serp_node)
_builder.add_node("generate_node", generate_node)

# Entry point
_builder.add_edge(START, "router")

# Conditional fan-out from router
_builder.add_conditional_edges(
    "router",
    route_to_tools,
    ["rag_node", "serp_node", "generate_node"],
)

# All tool nodes funnel into the generator
_builder.add_edge("rag_node",  "generate_node")
_builder.add_edge("serp_node", "generate_node")

# Generator is the terminal node
_builder.add_edge("generate_node", END)

# ── Compile & export ────────────────────────────────────────────────────────
app = _builder.compile()