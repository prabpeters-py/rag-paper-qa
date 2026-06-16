"""
DEPLOYMENT-READY RAG APP
========================
Same RAG system, adjusted to run on Streamlit Community Cloud:
- Reads the API key from Streamlit Secrets when deployed, or .env locally.
- Uses an in-memory Chroma client (rebuilt on each cold start, fine for a demo).

Files needed in the GitHub repo:
    rag_app.py            (this file, renamed)
    requirements.txt      (minimal - see below)
    2606_00922v1.pdf      (the paper)
Do NOT push: venv/, .env, chroma_db/, chroma_db_week2/
"""

import os
import streamlit as st
import chromadb
import anthropic
from pypdf import PdfReader

PDF_PATH = "2606_00922v1.pdf"

PRICE_INPUT_PER_MTOK = 3.0
PRICE_OUTPUT_PER_MTOK = 15.0


# API KEY - works both locally and when deployed
def get_api_key():
    # Try Streamlit secrets first (used on Streamlit Cloud)
    try:
        return st.secrets["ANTHROPIC_API_KEY"]
    except Exception:
        pass
    # Fall back to .env for local runs
    from dotenv import load_dotenv
    load_dotenv()
    return os.getenv("ANTHROPIC_API_KEY")


API_KEY = get_api_key()


@st.cache_resource
def setup_rag():
    reader = PdfReader(PDF_PATH)
    full_text = "\n".join((p.extract_text() or "") for p in reader.pages)

    def chunk_text(text, chunk_size=1000, overlap=200):
        chunks, start = [], 0
        while start < len(text):
            chunks.append(text[start:start + chunk_size])
            start += chunk_size - overlap
        return chunks

    chunks = chunk_text(full_text)

    client = chromadb.Client()
    collection = client.get_or_create_collection(name="paper")
    if collection.count() == 0:
        collection.add(
            documents=chunks,
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            metadatas=[{"chunk_number": i} for i in range(len(chunks))],
        )

    llm = anthropic.Anthropic(api_key=API_KEY)
    return collection, llm


def answer_question(collection, llm, question, n_results=4):
    results = collection.query(query_texts=[question], n_results=n_results)
    docs = results["documents"][0]
    metas = results["metadatas"][0]

    context_block = ""
    for i, (doc, meta) in enumerate(zip(docs, metas), start=1):
        context_block += f"[Source {i} | chunk {meta['chunk_number']}]:\n{doc}\n\n"

    prompt = f"""You are a careful research assistant. Answer the question
using ONLY the sources provided below. If the answer is not in the sources,
say so plainly. After each claim, cite the source number(s) like [Source 2].

SOURCES:
{context_block}

QUESTION: {question}

ANSWER:"""

    response = llm.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.content[0].text
    usage = response.usage
    cost = (usage.input_tokens / 1_000_000 * PRICE_INPUT_PER_MTOK +
            usage.output_tokens / 1_000_000 * PRICE_OUTPUT_PER_MTOK)
    return answer, list(zip(docs, metas)), usage, cost


# UI
st.set_page_config(page_title="Scientific Paper Q&A", page_icon="paper")
st.title("Scientific Paper Q&A")
st.caption("Ask questions about a radiotherapy LLM research paper. "
           "Answers are grounded in the paper with citations.")

if not API_KEY:
    st.error("No API key found. Set ANTHROPIC_API_KEY in Streamlit secrets (deployed) "
             "or in a .env file (local).")
    st.stop()

collection, llm = setup_rag()

question = st.text_input(
    "Your question:",
    placeholder="e.g. How many planning steps did the guided agent need?",
)

if st.button("Ask") and question:
    with st.spinner("Retrieving and generating..."):
        answer, sources, usage, cost = answer_question(collection, llm, question)

    st.subheader("Answer")
    st.write(answer)

    with st.expander("Sources used (the chunks fed to Claude)"):
        for i, (doc, meta) in enumerate(sources, start=1):
            preview = doc[:300].replace("\n", " ")
            st.markdown(f"**Source {i}** (chunk {meta['chunk_number']}): {preview}...")

    st.caption(
        f"Tokens - in: {usage.input_tokens}, out: {usage.output_tokens} "
        f"| Estimated cost: ${cost:.5f}"
    )

st.divider()
st.caption("Built with Chroma + Claude. A RAG demo over scientific papers.")
