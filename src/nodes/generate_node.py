from langchain_core.messages import HumanMessage, SystemMessage
from langchain_groq import ChatGroq

from src.state import AgentState
from src.utils.config import GROQ_API_KEY


# ── LLM initialisation ──────────────────────────────────────────────────────
_llm = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.3, api_key=GROQ_API_KEY)

_FALLBACK_MESSAGE = (
    "I'm sorry, I don't understand your query and cannot provide a reliable answer. "
    "Could you please rephrase or ask something related to Debales AI or general topics?"
)

_SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful and precise Debales AI assistant.

Your ONLY job is to answer the user's question using the CONTEXT and CONVERSATION HISTORY provided below.

RULES (non-negotiable):
1. Answer STRICTLY from the provided context. Do NOT use external knowledge.
2. If the context does not contain enough information, respond with:
   "I don't have enough information to answer that based on the available context."
3. Do NOT fabricate facts, statistics, names, or URLs.
4. Be concise, professional, and helpful.
5. Use the conversation history to understand follow-up questions and references
   like "it", "that", "the previous answer", etc.
Do not start answer with according to provided context avoid thesse phrases.
--- CONVERSATION HISTORY (last 2 exchanges) ---
{history}
--- HISTORY END ---

--- CONTEXT START ---
{context}
--- CONTEXT END ---
"""


# ── Node function ───────────────────────────────────────────────────────────
def generate_node(state: AgentState) -> dict:
    """Synthesises the final answer from gathered context.

    Anti-hallucination rule: if route is 'unknown', short-circuit and return
    the fallback message *without* calling the LLM.
    """
    print("[Generator] Synthesising final answer...")

    # ── Free-form answer for unclassified / conversational queries ─────────────
    if state.get("route") == "unknown":
        print("   -> Route is 'unknown' - answering freely from model knowledge")
        history = state.get("chat_history", "").strip()
        unknown_prompt = (
            "You are a friendly and helpful AI assistant for Debales AI. "
            "Answer the user's message naturally and helpfully using your own knowledge. "
            "Keep the response concise and conversational."
        )
        if history:
            unknown_prompt += f"\n\nConversation so far:\n{history}"
        response = _llm.invoke([
            SystemMessage(content=unknown_prompt),
            HumanMessage(content=state["query"]),
        ])
        return {"final_answer": response.content}

    # ── Build combined context from whichever nodes ran ─────────────────────
    context_parts: list[str] = []

    rag = state.get("rag_context", "").strip()
    serp = state.get("serp_context", "").strip()

    if rag:
        context_parts.append(f"### Debales AI Knowledge Base\n{rag}")
    if serp:
        context_parts.append(f"### Web Search Results\n{serp}")

    combined_context = "\n\n".join(context_parts) if context_parts else "No context available."
    history = state.get("chat_history", "").strip() or "No previous conversation."

    # ── Invoke LLM ──────────────────────────────────────────────────────────
    system_prompt = _SYSTEM_PROMPT_TEMPLATE.format(
        context=combined_context,
        history=history,
    )
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=state["query"]),
    ]

    response = _llm.invoke(messages)
    print("   -> Answer generated successfully")
    return {"final_answer": response.content}
