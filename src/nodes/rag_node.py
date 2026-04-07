import os

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings

from src.state import AgentState


# ── Vector DB initialisation (lazy singleton pattern) ───────────────────────
# Resolve path relative to project root regardless of where the app is launched
_VECTOR_DB_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
    "vector_db",
)

_embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

_vector_db = Chroma(
    persist_directory=_VECTOR_DB_PATH,
    embedding_function=_embeddings,
)

_retriever = _vector_db.as_retriever(search_kwargs={"k": 4})


# ── Node function ───────────────────────────────────────────────────────────
def rag_node(state: AgentState) -> dict:
    """Retrieves the top-4 relevant chunks from ChromaDB for the query."""
    print("[RAG] Fetching Debales AI context...")

    docs = _retriever.invoke(state["query"])

    if not docs:
        rag_context = "No relevant Debales AI content found in the knowledge base."
    else:
        rag_context = "\n\n".join(
            f"[Chunk {i + 1}]\n{doc.page_content}" for i, doc in enumerate(docs)
        )

    print(f"   -> Retrieved {len(docs)} chunk(s)")
    return {"rag_context": rag_context}
