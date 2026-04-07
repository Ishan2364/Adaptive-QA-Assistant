from langchain_community.utilities import SerpAPIWrapper

from src.state import AgentState


# ── SerpAPI initialisation ──────────────────────────────────────────────────
_search = SerpAPIWrapper()


# ── Node function ───────────────────────────────────────────────────────────
def serp_node(state: AgentState) -> dict:
    """Performs a web search via SerpAPI and returns the results as context."""
    print("[SERP] Fetching web search results...")

    try:
        results = _search.run(state["query"])
        print("   -> Web search succeeded")
    except Exception as exc:  # noqa: BLE001
        results = f"Web search failed: {exc}"
        print(f"   -> Web search failed: {exc}")

    return {"serp_context": results}
