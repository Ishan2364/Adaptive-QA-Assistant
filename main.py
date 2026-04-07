import asyncio
import atexit
import sys

# ── Windows Python 3.12 asyncio fix ─────────────────────────────────────────
# Python 3.12 on Windows defaults to ProactorEventLoop which conflicts with
# Streamlit's internal asyncio runtime (SelectorEventLoop expected).
# Additionally, Streamlit's stop/signal handler calls call_soon_threadsafe()
# on an already-closed loop during interpreter teardown, raising:
#   RuntimeError: Event loop is closed
#   RuntimeError: cannot schedule new futures after interpreter shutdown
# We apply three layers of defence:
#   1. Force SelectorEventLoop via WindowsSelectorEventLoopPolicy
#   2. Apply nest_asyncio to allow nested event loop calls
#   3. Register an atexit handler that silences teardown RuntimeErrors
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    try:
        import nest_asyncio
        nest_asyncio.apply()
    except ImportError:
        pass  # nest_asyncio is optional; skip if not installed

    def _silence_event_loop_closed(func):
        """Wrap a function to swallow RuntimeError about closed event loops."""
        def wrapper(*args, **kwargs):
            try:
                return func(*args, **kwargs)
            except RuntimeError as exc:
                msg = str(exc)
                if "Event loop is closed" in msg or "cannot schedule" in msg:
                    pass  # suppress Windows teardown noise
                else:
                    raise
        return wrapper

    # Patch the asyncio BaseEventLoop.call_soon_threadsafe to suppress on close
    asyncio.BaseEventLoop.call_soon_threadsafe = _silence_event_loop_closed(
        asyncio.BaseEventLoop.call_soon_threadsafe
    )

# Fix: Windows terminal defaults to cp1252 which can't encode Unicode box-drawing
# characters (└─) or emoji used in node print() statements. Reconfigure to UTF-8.
# This also affects threads spawned by LangGraph for parallel node execution.
if sys.stdout.encoding and sys.stdout.encoding.lower() != "utf-8":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if sys.stderr.encoding and sys.stderr.encoding.lower() != "utf-8":
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import streamlit as st

from src.graph import app
from src.state import AgentState

# ── Page configuration ──────────────────────────────────────────────────────
st.set_page_config(
    page_title="Debales AI Assistant",
    page_icon="https://debales.ai/assets/images/logo.png",
    layout="centered",
)

# ── Custom CSS for a polished look ──────────────────────────────────────────
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* Hide default Streamlit header and adjust main padding */
    [data-testid="stHeader"] {
        display: none;
    }
    .block-container {
        padding-top: 6rem !important;
    }

    /* Main background mimicking debales.ai */
    .stApp {
        background: radial-gradient(circle at 50% -20%, #2f125a 0%, #05000a 60%) !important;
        background-color: #05000a !important;
        color: white;
    }

    /* Fixed Navigation Bar */
    .debales-nav {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 70px;
        background: rgba(5, 0, 10, 0.7);
        backdrop-filter: blur(12px);
        -webkit-backdrop-filter: blur(12px);
        display: flex;
        align-items: center;
        justify-content: space-between;
        padding: 0 40px;
        z-index: 999999;
        border-bottom: 1px solid rgba(255,255,255,0.05);
    }
    
    .debales-logo {
        font-weight: 700;
        font-size: 1.25rem;
        color: white !important;
        text-decoration: none;
        display: flex;
        align-items: center;
        gap: 10px;
    }
    
    .debales-logo-icon {
        background: linear-gradient(135deg, #7b2ff7, #1eb9ff);
        border-radius: 4px;
        width: 20px;
        height: 20px;
        display: inline-block;
        box-shadow: 0 0 10px rgba(123, 47, 247, 0.5);
    }

    .debales-links {
        display: flex;
        gap: 32px;
        font-weight: 500;
        font-size: 0.9rem;
    }

    .debales-links a {
        color: rgba(255,255,255,0.7) !important;
        text-decoration: none;
        transition: color 0.2s;
    }
    
    .debales-links a:hover {
        color: white !important;
    }

    .debales-auth {
        display: flex;
        gap: 16px;
        align-items: center;
    }

    .debales-btn-outline {
        border: 1px solid rgba(255,255,255,0.2);
        background: transparent;
        color: white !important;
        padding: 8px 20px;
        border-radius: 999px;
        text-decoration: none;
        font-size: 0.85rem;
        font-weight: 500;
        transition: background 0.2s, border-color 0.2s;
    }
    .debales-btn-outline:hover {
        background: rgba(255,255,255,0.05);
        border-color: rgba(255,255,255,0.4);
    }

    .debales-btn-solid {
        background: white;
        color: black !important;
        padding: 8px 20px;
        border-radius: 999px;
        text-decoration: none;
        font-size: 0.85rem;
        font-weight: 600;
        transition: opacity 0.2s;
    }
    .debales-btn-solid:hover {
        opacity: 0.9;
    }

    /* Chat bubbles and inputs */
    [data-testid="stChatMessage"] {
        background: rgba(255, 255, 255, 0.03) !important;
        border: 1px solid rgba(255, 255, 255, 0.05) !important;
        border-radius: 12px;
        backdrop-filter: blur(8px);
        margin-bottom: 0.6rem;
    }
    
    [data-testid="stChatInput"] {
        border-color: rgba(255,255,255,0.1) !important;
        background: rgba(0,0,0,0.4) !important;
    }

    /* Header pill / tags */
    .header-pill {
        display: inline-block;
        background: linear-gradient(90deg, #7b2ff7, #f107a3);
        color: white;
        padding: 4px 16px;
        border-radius: 999px;
        font-size: 0.75rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        margin-bottom: 1rem;
    }

    /* Route badge */
    .route-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 999px;
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.04em;
    }
    .badge-debales  { background: #7b2ff722; color: #b07eff; border: 1px solid #7b2ff7; }
    .badge-general  { background: #0ea5e922; color: #38bdf8; border: 1px solid #0ea5e9; }
    .badge-mixed    { background: #f107a322; color: #f472b6; border: 1px solid #f107a3; }
    .badge-unknown  { background: #6b728022; color: #9ca3af; border: 1px solid #6b7280; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Header Navigation Bar ───────────────────────────────────────────────────
st.markdown(
    """
    <div class="debales-nav">
        <a href="https://debales.ai/" target="_blank" class="debales-logo">
            <span class="debales-logo-icon"></span> Debales.ai
        </a>
        <div class="debales-links">
            <a href="https://debales.ai/logistics?utm_source=debales&utm_medium=website&utm_campaign=navbar_link&utm_content=homepage" target="_blank">Logistics</a>
            <a href="https://debales.ai/ecommerce?utm_source=debales&utm_medium=website&utm_campaign=navbar_link&utm_content=homepage" target="_blank">E-commerce</a>
            <a href="https://debales.ai/integrations" target="_blank">Integrations</a>
            <a href="https://debales.ai/ai-agent" target="_blank">AI Agents</a>
            <a href="https://debales.ai/blog" target="_blank">Blog</a>
            <a href="https://debales.ai/case-studies" target="_blank">Case Studies</a>
        </div>
        <div class="debales-auth">
            <a href="https://debales.ai/signup" target="_blank" class="debales-btn-outline">Sign Up</a>
            <a href="https://debales.ai/signin" target="_blank" class="debales-btn-solid">Sign In</a>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Title Area ──────────────────────────────────────────────────────────────
st.markdown('<div align="center"><div class="header-pill">powered by Groq · LangGraph · RAG</div></div>', unsafe_allow_html=True)
st.markdown('<h1 style="text-align: center; font-weight: 700; margin-bottom: 0;">AI Agent Assistant</h1>', unsafe_allow_html=True)
st.markdown('<p style="text-align: center; color: rgba(255,255,255,0.7); margin-bottom: 2rem;">Automate quoting, load building, and customer service. Ask me anything.</p>', unsafe_allow_html=True)

# ── Session state ───────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []


# ── Memory helper ────────────────────────────────────────────────────────────
def _build_chat_history(messages: list, n: int = 2) -> str:
    """Return the last `n` user/assistant exchange pairs as a formatted string.

    Each pair is formatted as:
        User: <question>
        Assistant: <answer>
    Pairs are separated by blank lines for readability.
    """
    # Collect only user + assistant messages (skip badge metadata)
    pairs = []
    user_msg = None
    for msg in messages:
        if msg["role"] == "user":
            user_msg = msg["content"]
        elif msg["role"] == "assistant" and user_msg is not None:
            pairs.append((user_msg, msg["content"]))
            user_msg = None

    # Keep the last n pairs only
    recent = pairs[-n:] if len(pairs) >= n else pairs
    if not recent:
        return ""

    lines = []
    for user, assistant in recent:
        lines.append(f"User: {user}")
        lines.append(f"Assistant: {assistant}")
        lines.append("")  # blank line between pairs

    return "\n".join(lines).strip()


# ── Render chat history ─────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "assistant" and "badge" in msg:
            st.markdown(msg["badge"], unsafe_allow_html=True)
        st.markdown(msg["content"])

# ── Input ───────────────────────────────────────────────────────────────────
if user_input := st.chat_input("Ask me anything..."):

    # Show the user message immediately
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # ── Run the agent with live status display ──────────────────────────────
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()
        badge_placeholder  = st.empty()

        route_label = "unknown"
        final_answer = "I was unable to generate a response."

        _ROUTE_META = {
            "debales": ("📚 Searching Debales AI knowledge base…",  "badge-debales",  "debales"),
            "general": ("🌐 Searching the web…",                    "badge-general",  "general"),
            "mixed":   ("📚🌐 Searching knowledge base & web…",     "badge-mixed",    "mixed"),
            "unknown": ("🤷 Query not understood — skipping tools", "badge-unknown",  "unknown"),
        }

        initial_state: AgentState = {
            "query":        user_input,
            "route":        "unknown",
            "rag_context":  "",
            "serp_context": "",
            "final_answer": "",
            "chat_history": _build_chat_history(st.session_state.messages, n=2),
        }

        with st.status("🧠 Thinking…", expanded=True) as status_box:

            for node_output in app.stream(
                initial_state,
                stream_mode="updates",
            ):
                if "router" in node_output:
                    route_label = node_output["router"].get("route", "unknown")
                    status_msg, _, _ = _ROUTE_META.get(route_label, _ROUTE_META["unknown"])
                    st.write(f"🚦 **Router decided:** `{route_label}`")
                    st.write(status_msg)

                if "rag_node" in node_output:
                    st.write("✅ RAG retrieval complete")

                if "serp_node" in node_output:
                    st.write("✅ Web search complete")

                if "generate_node" in node_output:
                    final_answer = node_output["generate_node"].get(
                        "final_answer", final_answer
                    )
                    st.write("✅ Answer generated")

            status_box.update(label="✅ Done!", state="complete", expanded=False)

        # Build the route badge HTML
        _, badge_class, badge_text = _ROUTE_META.get(route_label, _ROUTE_META["unknown"])
        badge_html = (
            f'<span class="route-badge {badge_class}">Route: {badge_text}</span>'
        )

        # Render badge + answer
        badge_placeholder.markdown(badge_html, unsafe_allow_html=True)
        answer_placeholder.markdown(final_answer)

    # ── Persist to chat history ─────────────────────────────────────────────
    st.session_state.messages.append({
        "role":    "assistant",
        "content": final_answer,
        "badge":   badge_html,
    })
