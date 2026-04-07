from typing import Literal

from langchain_groq import ChatGroq
from pydantic import BaseModel, Field

from src.state import AgentState
from src.utils.config import GROQ_API_KEY


# ── Pydantic schema for structured LLM output ──────────────────────────────
class RouteDecision(BaseModel):
    """Forces the LLM to return a single, validated routing label."""
    decision: Literal["debales", "general", "mixed", "unknown"] = Field(
        description=(
            "Classify the user query:\n"
            "- 'debales'  → questions about Debales AI (products, blog, team, pricing, services)\n"
            "- 'general'  → general world knowledge, other companies, or current events\n"
            "- 'mixed'    → requires BOTH Debales-specific info AND general web knowledge\n"
            "- 'unknown'  → casual conversation, greetings, small talk (e.g. 'Hi', 'How are you?',\n"
            "               'Thanks'), OR truly unanswerable / incoherent input"
        )
    )


# ── Node function ───────────────────────────────────────────────────────────
_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0, api_key=GROQ_API_KEY)
_structured_llm = _llm.with_structured_output(RouteDecision)


def router_node(state: AgentState) -> dict:
    """Classifies the user query and sets the routing decision in state."""
    print("[Router] Classifying query...")

    prompt = (
        "You are a routing assistant for Debales AI. "
        "Analyze the following query and classify it using one of the four labels.\n\n"
        f'Query: "{state["query"]}"'
    )

    result: RouteDecision = _structured_llm.invoke(prompt)
    print(f"   -> Route decided: {result.decision}")
    return {"route": result.decision}
