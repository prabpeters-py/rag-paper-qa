# Scientific Paper Q&A — A RAG System

A Retrieval-Augmented Generation (RAG) application that answers questions about a scientific research paper, with answers grounded in the source document and backed by citations.

**Live demo:** https://prab-rag-papers.streamlit.app

Built with ChromaDB (vector search) and Claude (answer generation), deployed on Streamlit Community Cloud.

---

## What it does

Ask a natural-language question about the paper, and the system:

1. **Retrieves** the most relevant passages from the document using semantic (vector) search — matching on meaning, not keywords.
2. **Augments** your question with those retrieved passages to build a focused prompt.
3. **Generates** a grounded answer with Claude, citing which sources it used (`[Source 1]`, `[Source 2]`, ...).

Because the model answers only from the retrieved passages, it stays grounded in the actual document and avoids making things up. If the answer isn't in the paper, it says so.

The demo paper is *"A Machine-to-Machine Knowledge-Guided LLM Agent for Generalizable Radiotherapy Treatment Planning"* (arXiv 2606.00922), chosen because it combines LLMs, reinforcement learning, and biomedical physics — and because it contains tables, which are a known challenge for document ingestion.

## How it works

```
Ingestion (once):   PDF → extract text → chunk → embed → store in ChromaDB
Query time:         question → retrieve top chunks → build prompt → Claude generates cited answer
```

- **Chunking** with overlap so ideas near a boundary aren't cut in half.
- **Embeddings** via ChromaDB's built-in model for semantic retrieval.
- **Grounded generation** with Claude, instructed to answer only from retrieved context and cite sources.
- **Cost/usage readout** — each answer shows token counts and an estimated cost, reflecting production-minded design.

## Tech stack

- **Python 3.13**
- **ChromaDB** — vector database / semantic search
- **Anthropic Claude** — answer generation
- **pypdf** — PDF text extraction
- **Streamlit** — web interface and hosting

## Running locally

```bash
# clone and enter the repo
git clone https://github.com/prabpeters-py/rag-paper-qa.git
cd rag-paper-qa

# create and activate a virtual environment (Python 3.13)
py -3.13 -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # macOS / Linux

# install dependencies
pip install -r requirements.txt

# add your Anthropic API key
echo ANTHROPIC_API_KEY=sk-ant-your-key-here > .env

# run
streamlit run rag_app.py
```

The API key is read from a local `.env` file (never committed) or, when deployed, from Streamlit secrets.

## Repository contents

| File | Purpose |
|------|---------|
| `rag_app.py` | The deployed Streamlit RAG application |
| `rag_week1.py` | Standalone: basic semantic retrieval over plain text |
| `rag_week2.py` | Standalone: PDF ingestion + full RAG loop with citations |
| `table_qa.py` | Standalone: LLM reasoning over an extracted table |
| `requirements.txt` | Dependencies |

## Notes

- This is a learning / portfolio project demonstrating the core RAG pattern end to end.
- Planned extensions: reranking for better retrieval quality, user-uploaded PDFs, and per-answer confidence scoring.
