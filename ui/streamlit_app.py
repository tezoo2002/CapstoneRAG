"""
Streamlit demo for CapstoneRAG — interactive end-to-end RAG over RAGBench.

Lets the user pick:
  - one of the 5 RAGBench domains
  - one of the existing experiment configs (default: grounded_complete_rerank)
  - per_example mode (each question's gold docs become the corpus, fast) or
    pooled mode (the full domain corpus is indexed once, slower but realistic)

Then the user types a question and sees:
  - the final answer
  - the chunks that were retrieved + reranked + repacked
  - per-stage timing
  - whether the query_classifier (PDF Stage 1) decided to retrieve

Run locally:
    cd CapstoneRAG
    pip install -r requirements.txt streamlit
    export GEMINI_API_KEY=…   # OR run `ollama serve &` for local LLM
    streamlit run ui/streamlit_app.py

Note on first-run latency: pooled mode indexes the entire domain corpus on
first access (e.g. ~14 K chunks for GenKnowledge); subsequent questions on the
same (domain, config) reuse the cached pipeline. per_example mode reindexes
only that question's 4 gold docs — fast both first-time and steady-state.
"""

from __future__ import annotations

import time
from pathlib import Path

import streamlit as st

# Register all light components (chunkers, retrievers, prompts, classifiers, summarizers).
# Heavy ones (sentence-transformers embedder, cross-encoder reranker, ollama generator)
# self-register only after their `load_*()` is called below.
import src  # noqa: F401 — registers light components
from src.config import load_config
from src.embeddings import load_embedders
from src.generation import load_generators
from src.reranking import load_rerankers
from src.segmentation import load_nltk_splitter
from src.pipeline import build_pipeline
from src.data_loader import DOMAINS, load_domain

# Heavy registrations (CPU torch, faiss-cpu) — only happen on first import; cheap to call.
load_embedders()
load_generators()
load_rerankers()
load_nltk_splitter()


REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = REPO_ROOT / "configs"


# ---------------------------------------------------------------------------
# Cached resources (Streamlit caches per (config_path, domain, mode))
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def _build_for(config_path: str, domain: str, corpus_mode: str):
    """Load YAML → patch domain + corpus_mode → build pipeline (no docs yet).

    Returns (pipeline, num_indexed_chunks). For pooled mode this also pre-indexes
    the entire domain corpus, so first-call latency is large but every subsequent
    question is fast. For per_example mode no documents are indexed up front —
    the user picks a question and we index that one's docs on demand.
    """
    cfg = load_config(config_path)
    # Override the YAML's hard-coded domain + corpus_mode with the user's choices.
    object.__setattr__(cfg, "domain", domain)
    object.__setattr__(cfg.index, "params",
                       {**cfg.index.params, "corpus_mode": corpus_mode})

    pipe = build_pipeline(cfg)
    n_indexed = 0

    if corpus_mode == "pooled":
        # Pool every doc in the domain (test split) and index once.
        examples = load_domain(domain, split="test", n=None)
        # Dedupe documents by content hash to avoid duplicate chunks.
        seen: set[str] = set()
        docs: list[str] = []
        doc_ids: list[str] = []
        for i, ex in enumerate(examples):
            for j, d in enumerate(ex.get("documents") or []):
                if not d or d in seen:
                    continue
                seen.add(d)
                docs.append(d)
                doc_ids.append(f"{ex.get('_config','d')}_{i}_{j}")
        n_indexed = pipe.index_documents(docs, doc_ids=doc_ids)

    return pipe, n_indexed


@st.cache_data(show_spinner=False)
def _list_examples(domain: str, n_preview: int = 50):
    """Show n example RAGBench questions for the chosen domain so the user can pick one."""
    examples = load_domain(domain, split="test", n=n_preview)
    return [
        {
            "id": ex.get("id") or f"{ex.get('_config')}_{i}",
            "config": ex.get("_config", ""),
            "question": ex.get("question", ""),
            "documents": ex.get("documents", []),
        }
        for i, ex in enumerate(examples)
    ]


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------
st.set_page_config(page_title="CapstoneRAG Demo", page_icon="🔎", layout="wide")
st.title("🔎 CapstoneRAG — RAG over RAGBench")
st.caption(
    "Pipeline: Retrieval → Reranking → Repacking → Generation. "
    "Query-Classification (Stage 1) and Summarization (Stage 5) are **opt-in** "
    "and OFF by default — only used when the chosen config declares them. "
    "Dataset: [rungalileo/ragbench](https://huggingface.co/datasets/rungalileo/ragbench)."
)

# --- Sidebar: domain + config + mode ---
with st.sidebar:
    st.header("Pipeline settings")
    domain = st.selectbox("Domain", DOMAINS, index=DOMAINS.index("CustomerSupport") if "CustomerSupport" in DOMAINS else 0)

    config_files = sorted(p.name for p in CONFIG_DIR.glob("*.yaml"))
    default_cfg = "grounded_complete_rerank.yaml"
    default_idx = config_files.index(default_cfg) if default_cfg in config_files else 0
    config_file = st.selectbox("Config", config_files, index=default_idx)

    corpus_mode = st.radio(
        "Corpus mode",
        ["per_example", "pooled"],
        index=0,
        help=(
            "**per_example**: each question's own 4 gold docs are indexed (fast, RAGBench's default). "
            "**pooled**: the entire domain corpus is indexed once (slow first call, realistic RAG)."
        ),
    )

    st.divider()
    st.caption(
        "**Stages** (✱ = opt-in, only runs if config declares it)\n"
        "1. ✱ Query classifier (heuristic / always-retrieve) — OFF by default\n"
        "2. Retriever (dense / hybrid / bm25)\n"
        "3. Reranker (cross-encoder, optional)\n"
        "4. Repacker (forward / reverse / sides)\n"
        "5. ✱ Summarizer (lexical / extractive_embedding / none) — OFF by default\n"
        "6. Generator (Ollama / HF / Groq)"
    )

# --- Build pipeline for chosen settings (cached) ---
config_path = str(CONFIG_DIR / config_file)
with st.spinner(f"Building pipeline (mode={corpus_mode})…"):
    try:
        pipeline, n_indexed = _build_for(config_path, domain, corpus_mode)
    except Exception as e:
        st.error(f"Pipeline build failed: {type(e).__name__}: {e}")
        st.stop()

if corpus_mode == "pooled":
    st.success(f"Indexed **{n_indexed:,}** chunks across **{domain}**.")

# --- Pick / type a question ---
tab_pick, tab_type = st.tabs(["Pick a RAGBench question", "Type your own"])

selected_question: str | None = None
selected_docs: list[str] | None = None

with tab_pick:
    examples = _list_examples(domain, n_preview=50)
    if examples:
        labels = [f"[{ex['config']}] {ex['question'][:120]}" for ex in examples]
        idx = st.selectbox("RAGBench example", range(len(labels)), format_func=lambda i: labels[i])
        selected_question = examples[idx]["question"]
        selected_docs = examples[idx]["documents"]
    else:
        st.warning("No examples loaded.")

with tab_type:
    typed = st.text_area("Your question:", height=80, placeholder="e.g., How do I reset my router?")
    if typed.strip():
        selected_question = typed.strip()
        selected_docs = None  # use the (already-indexed) pooled corpus, OR no corpus if per_example

ask = st.button("Ask", type="primary", disabled=not selected_question)

# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------
if ask and selected_question:
    # If per_example mode + we have the gold docs, index them just-in-time.
    if corpus_mode == "per_example" and selected_docs:
        pipeline.reset_index()
        pipeline.index_documents(selected_docs)
    elif corpus_mode == "per_example" and not selected_docs:
        st.warning(
            "per_example mode + a typed question = no documents to index. "
            "Switch to pooled mode in the sidebar to ask free-form questions."
        )

    with st.spinner("Running pipeline…"):
        t0 = time.perf_counter()
        try:
            out = pipeline.answer(selected_question)
        except Exception as e:
            st.error(f"Pipeline failed: {type(e).__name__}: {e}")
            st.stop()
        latency_ms = (time.perf_counter() - t0) * 1000

    # --- Answer ---
    st.subheader("Answer")
    st.write(out.get("answer") or "_(empty)_")

    # --- Top-line metrics ---
    col1, col2, col3 = st.columns(3)
    col1.metric("Total latency", f"{latency_ms:.0f} ms")
    col2.metric("Sources used", len(out.get("sources", [])))
    col3.metric(
        "Needs retrieval",
        "yes" if out.get("needs_retrieval", True) else "no — bypassed",
    )

    # --- Sources ---
    sources = out.get("sources", [])
    if sources:
        with st.expander(f"📄 Context chunks ({len(sources)})", expanded=True):
            for i, rc in enumerate(sources, 1):
                # rc = RetrievedChunk(chunk=Chunk(text, doc_id, ...), score, rank)
                ch = rc.chunk
                st.markdown(f"**[{i}]**  doc=`{ch.doc_id}` chunk=`{ch.chunk_id}` rank={rc.rank} score={rc.score:.3f}")
                st.write(ch.text)
                st.divider()

    # --- Raw output ---
    with st.expander("🔧 Raw response"):
        st.json({
            "answer": out.get("answer"),
            "needs_retrieval": out.get("needs_retrieval", True),
            "n_sources": len(sources),
            "context_chars": len(out.get("context", "") or ""),
            "latency_ms": round(latency_ms),
            "config_file": config_file,
            "domain": domain,
            "corpus_mode": corpus_mode,
        })
