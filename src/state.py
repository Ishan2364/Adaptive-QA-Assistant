from typing import TypedDict, Literal


class AgentState(TypedDict):
    """Shared state passed between all LangGraph nodes."""
    query: str
    route: Literal["debales", "general", "mixed", "unknown"]
    rag_context: str
    serp_context: str
    final_answer: str
    chat_history: str  # Last N exchanges formatted as "User: ...\nAssistant: ..."
