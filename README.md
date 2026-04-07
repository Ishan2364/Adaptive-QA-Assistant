<div align="center">

# 🤖 Debales AI Assistant

### An Intelligent, Context-Aware AI Agent powered by LangGraph, Groq & RAG

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![LangGraph](https://img.shields.io/badge/LangGraph-Graph_Orchestration-1C3C3C?style=for-the-badge)](https://langchain-ai.github.io/langgraph/)
[![Groq](https://img.shields.io/badge/Groq-llama--3.3--70b-F55036?style=for-the-badge)](https://console.groq.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector_Store-6C5CE7?style=for-the-badge)](https://trychroma.com)

> A production-ready conversational AI that dynamically routes queries between a **local RAG knowledge base** and **live web search**, with short-term **conversation memory** — all orchestrated by a LangGraph state machine.

</div>

---

## ✨ Features at a Glance

| Feature | Description |
|---|---|
| 🧠 **Intelligent Routing** | LLM-powered router classifies every query and picks the optimal data source |
| 📚 **RAG (Knowledge Base)** | Retrieves answers from scraped Debales AI website content using vector search |
| 🌐 **Live Web Search** | Falls back to SerpAPI for general or time-sensitive queries |
| ⚡ **Parallel Execution** | "Mixed" queries run RAG + Web Search simultaneously via LangGraph fan-out |
| 💬 **Conversation Memory** | Remembers the last 2 exchanges so follow-up questions work naturally |
| 🛡️ **Anti-Hallucination** | LLM is strictly instructed to only answer from provided context |
| 🎨 **Premium UI** | Dark glassmorphism Streamlit interface with live thought-process display |

---

## 🏗️ Architecture & Workflow

The agent is built as a **directed graph** using LangGraph. Every user message flows through the following pipeline:

```
┌─────────────────────────────────────────────────────────────┐
│                        USER QUERY                           │
└──────────────────────────┬──────────────────────────────────┘
                           │
                    ┌──────▼──────┐
                    │   ROUTER    │  ← Groq LLM classifies query
                    │    NODE     │    into one of 4 categories
                    └──────┬──────┘
                           │
          ┌────────────────┼─────────────────┐
          │                │                 │
    "debales"          "general"          "mixed"         "unknown"
          │                │            (PARALLEL)            │
    ┌─────▼─────┐    ┌─────▼─────┐  ┌────┴────┐            │
    │  RAG NODE │    │ SERP NODE │  │RAG+SERP │            │
    │(ChromaDB) │    │ (SerpAPI) │  │  both   │            │
    └─────┬─────┘    └─────┬─────┘  └────┬────┘            │
          │                │              │                  │
          └────────────────┴──────────────┘                  │
                           │                                 │
                    ┌──────▼──────┐◄────────────────────────┘
                    │  GENERATE   │  ← Groq LLM synthesises answer
                    │    NODE     │    using context + memory
                    └──────┬──────┘
                           │
                    ┌──────▼──────┐
                    │    FINAL    │
                    │   ANSWER    │
                    └─────────────┘
```

---

## 🔀 Routing Logic (Deep Dive)

The **Router Node** uses `llama-3.3-70b-versatile` with **structured output** (Pydantic model) to guarantee a valid classification every time. It classifies queries into exactly one of four labels:

| Route Label | When Used | Nodes Triggered |
|---|---|---|
| `debales` | Questions about Debales AI — products, services, blog, team, pricing | **RAG only** |
| `general` | General world knowledge, other companies, current events, concepts | **Web search only** |
| `mixed` | Comparisons or questions requiring both company info AND external knowledge | **RAG + Web search in parallel** |
| `unknown` | Gibberish, unanswerable, completely off-topic | **None** — instant fallback message |

> **Why structured output?** Using `llm.with_structured_output(RouteDecision)` forces the model to return a Pydantic-validated `Literal["debales", "general", "mixed", "unknown"]`. This eliminates free-text parsing and makes routing 100% deterministic.

---

## 📚 RAG System (Deep Dive)

**RAG = Retrieval-Augmented Generation** — the agent retrieves relevant company knowledge *before* asking the LLM to answer, grounding responses in facts.

### How It Works

```
User Query
    │
    ▼
HuggingFace Embeddings (all-MiniLM-L6-v2)
    │  Convert query to a 384-dimensional vector
    ▼
ChromaDB Vector Store (./vector_db)
    │  Cosine similarity search
    ▼
Top-4 Most Relevant Chunks
    │  Pre-scraped from Debales AI website & blog
    ▼
Injected into LLM System Prompt as Context
```

### Key Choices

- **Embeddings:** `all-MiniLM-L6-v2` — a fast, high-quality local model (no API cost, no internet required)
- **Vector DB:** ChromaDB persisted to `./vector_db` — pre-built by the scraper, loaded read-only at runtime
- **Chunk count:** Top **4 chunks** retrieved per query — balances context richness vs. token usage
- **Path resolution:** Uses `os.path.abspath(__file__)` so the vector DB is found correctly regardless of launch directory

---

## 💬 Conversation Memory (Deep Dive)

The agent maintains **short-term memory** across messages by extracting the last 2 user/assistant exchange pairs from Streamlit's session state and injecting them into the LLM's system prompt.

### How Memory Works

```python
# Before each query, main.py builds a history string:
"""
User: What services does Debales AI offer?
Assistant: Debales AI offers personalized recommendations, real-time support...

User: How much does it cost?
Assistant: Based on the context, pricing information indicates...
"""

# This string is passed to generate_node as state["chat_history"]
# and injected into the system prompt under CONVERSATION HISTORY
```

### What This Enables

- ✅ Follow-up questions: *"Tell me more about that"*  
- ✅ Pronoun references: *"What does **it** cost?"*  
- ✅ Context continuity: *"What was my previous question?"*  
- ✅ No external storage — pure in-memory, session-scoped

> **Design choice:** We store the last **2 pairs** (4 messages) to keep prompt size controlled while still enabling natural multi-turn conversation. You can change `n=2` in `main.py` to increase memory depth.

---

## 🛡️ Anti-Hallucination Design

Every response is protected by two layers:

1. **Router-level:** If route is `"unknown"`, the graph bypasses ALL tools and skips the LLM entirely — returning a static fallback message. No token usage, no hallucination risk.

2. **Prompt-level:** For all other routes, the LLM system prompt contains strict rules:
   ```
   RULES (non-negotiable):
   1. Answer STRICTLY from the provided context.
   2. If context is insufficient → say "I don't have enough information"
   3. Do NOT fabricate facts, statistics, names, or URLs.
   ```

---

## 🚀 Running Locally — Step by Step

### Prerequisites

- Python **3.10 or higher**
- A free [Groq API Key](https://console.groq.com/keys) (generous free tier)
- A [SerpAPI Key](https://serpapi.com/manage-api-key) (100 free searches/month)
- Git

---

### Step 1 — Clone the Repository

```bash
git clone <your-repo-url>
cd debales_ai_agent
```

---

### Step 2 — Create & Activate a Virtual Environment

```bash
# Create the virtual environment
python -m venv venv

# Activate it
# On Windows (PowerShell):
venv\Scripts\Activate.ps1

# On Windows (CMD):
venv\Scripts\activate.bat

# On macOS/Linux:
source venv/bin/activate
```

> You should see `(venv)` at the start of your terminal prompt.

---

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install takes 2-5 minutes — `sentence-transformers` and `chromadb` are heavy packages.

---

### Step 4 — Configure Environment Variables

```bash
# Copy the example file
copy .env.example .env       # Windows
cp .env.example .env         # macOS/Linux

# Open .env and fill in your keys
```

Edit `.env`:
```env
GROQ_API_KEY=gsk_your_actual_groq_key_here
SERPAPI_API_KEY=your_actual_serpapi_key_here
```

---

### Step 5 — Build the Vector Database

> ⚠️ **Skip this step** if `./vector_db` already exists (it was pre-built).  
> Only run this if you are setting up from scratch or want to refresh the knowledge base.

```bash
python data_ingestion/scraper.py
```

This will scrape the Debales AI website, chunk the content, embed it with `all-MiniLM-L6-v2`, and persist the ChromaDB store to `./vector_db`.

---

### Step 6 — Launch the App

```bash
streamlit run main.py
```

Open your browser at **http://localhost:8501** 🎉

---

### ⚠️ Windows-Specific Notes

If you see an `Event loop is closed` error when stopping the app — this is a known Python 3.12 + Windows asyncio issue and is already handled in `main.py`. It does **not** affect the app's functionality.

To cleanly kill all Streamlit processes before restarting:
```powershell
Get-Process -Name "streamlit" | Stop-Process -Force
```

---

## 📁 Project Structure

```
debales_ai_agent/
│
├── main.py                        ← Streamlit UI + memory helper
│
├── src/
│   ├── state.py                   ← AgentState TypedDict definition
│   ├── graph.py                   ← LangGraph StateGraph + compiled `app`
│   │
│   ├── nodes/
│   │   ├── router_node.py         ← Query classifier (Groq + Pydantic)
│   │   ├── rag_node.py            ← ChromaDB retriever (HuggingFace embeddings)
│   │   ├── serp_node.py           ← Web search (SerpAPI)
│   │   └── generate_node.py       ← Final answer synthesis (Groq LLM)
│   │
│   └── utils/
│       └── config.py              ← Env var loading & validation
│
├── data_ingestion/
│   └── scraper.py                 ← (Offline) Website scraper → ChromaDB
│
├── vector_db/                     ← Pre-built ChromaDB vector store
├── .streamlit/
│   └── config.toml                ← Streamlit config (file watcher disabled)
│
├── .env                           ← Your API keys (git-ignored)
├── .env.example                   ← Template for environment variables
├── requirements.txt               ← All Python dependencies
└── README.md                      ← This file
```

---

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM** | Groq `llama-3.3-70b-versatile` | Routing classification + answer generation |
| **Embeddings** | HuggingFace `all-MiniLM-L6-v2` | Local, free, high-quality text embeddings |
| **Vector DB** | ChromaDB | Persistent local vector store |
| **Web Search** | SerpAPI | Live general knowledge retrieval |
| **Orchestration** | LangGraph `StateGraph` | Graph-based agent workflow |
| **Framework** | LangChain | LLM/tool integrations |
| **UI** | Streamlit | Chat interface with live status |

---

## 📝 Environment Variables Reference

| Variable | Required | Where to Get |
|---|---|---|
| `GROQ_API_KEY` | ✅ Yes | [console.groq.com/keys](https://console.groq.com/keys) |
| `SERPAPI_API_KEY` | ✅ Yes | [serpapi.com/manage-api-key](https://serpapi.com/manage-api-key) |

---

<div align="center">

Built with ❤️ using **LangGraph** · **Groq** · **ChromaDB** · **Streamlit**

</div>
