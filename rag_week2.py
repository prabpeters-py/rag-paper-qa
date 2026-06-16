"""
WEEK 2 RAG SCRIPT — PDFs, TABLES, AND THE LLM ANSWER STEP
=========================================================
This builds on week 1. New things here:

  PART A: Extract text from a real PDF two ways, so you can SEE how a
          table survives (or doesn't) under different extractors.
  PART B: Chunk the text into pieces and store them in Chroma.
  PART C: Ask a question, retrieve the best chunks (week 1 retrieval).
  PART D: Hand those chunks to Claude, which writes a grounded answer
          WITH citations back to the source chunks. This is the full
          RAG loop: Retrieval -> Augmented -> Generation.

Setup before running (all in your activated venv):
    pip install chromadb anthropic pypdf pdfplumber python-dotenv
A .env file in this folder must contain:
    ANTHROPIC_API_KEY=sk-ant-...

Run it:  python rag_week2.py
"""

import os
import chromadb
from dotenv import load_dotenv

# Load the API key from your .env file so it's never written in code.
load_dotenv()

# ---- Point this at your PDF ----
PDF_PATH = "2606_00922v1.pdf"   # put the PDF in this same folder


# ======================================================================
# PART A: EXTRACT TEXT FROM THE PDF — TWO WAYS
# ======================================================================
# A PDF doesn't store "text" in a tidy way — it stores characters placed
# at x/y positions that LOOK like text and tables to your eye. Different
# libraries reconstruct that differently. We'll try two and compare.

# --- A1: pypdf — the simple, naive extractor ---
# Fast and easy, but it reads characters in roughly positional order and
# has NO understanding of table structure. Watch what it does to a table.
from pypdf import PdfReader

def extract_with_pypdf(path):
    reader = PdfReader(path)
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text)
    return pages

pypdf_pages = extract_with_pypdf(PDF_PATH)
print("=" * 70)
print(f"PART A1 — pypdf extracted {len(pypdf_pages)} pages.")
print("Here is how pypdf rendered PAGE 8 (which contains Table III):")
print("-" * 70)
print(pypdf_pages[7][:1500])   # page 8 is index 7
print("-" * 70)
print("Notice: the table's rows and numbers get flattened into a stream.")
print("The column structure is essentially lost. This is the core problem.\n")


# --- A2: pdfplumber — structure-aware, can detect tables ---
# pdfplumber analyzes the geometry of the page and can pull a table out
# as actual rows and columns (a list of lists), preserving the grid.
import pdfplumber

def extract_tables_with_pdfplumber(path, page_number):
    """Return any tables pdfplumber finds on a given page (1-indexed)."""
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[page_number - 1]
        return page.extract_tables()

print("=" * 70)
print("PART A2 — pdfplumber table detection on PAGE 8 (Table III):")
print("-" * 70)
tables_p8 = extract_tables_with_pdfplumber(PDF_PATH, 8)
if tables_p8:
    for t_idx, table in enumerate(tables_p8):
        print(f"\nTable {t_idx + 1} — {len(table)} rows detected:")
        for row in table:
            # Each row is a list of cell strings; None means an empty cell.
            cells = [(c if c is not None else "") for c in row]
            print("  | " + " | ".join(cells))
else:
    print("pdfplumber did not detect a bordered table here.")
print("-" * 70)
print("See the difference? pdfplumber keeps rows and columns intact,")
print("while pypdf flattened them. THIS is why production systems use")
print("structure-aware parsers for tables.\n")


# ======================================================================
# PART B: CHUNK THE TEXT AND STORE IT IN CHROMA
# ======================================================================
# We now take the pypdf text (good enough for the prose paragraphs),
# split it into overlapping chunks, and store each chunk in Chroma.
#
# WHY CHUNK: a whole 10-page paper as one entry would make retrieval
# useless — its embedding would blur every topic together. Smaller
# chunks each capture one idea, so retrieval can find the right piece.
#
# WHY OVERLAP: if we cut hard every N characters, we might slice a
# sentence — or an idea — in half at the boundary. Overlapping the
# chunks slightly means an idea that lands near a cut still appears
# whole in at least one chunk.

def chunk_text(text, chunk_size=1000, overlap=200):
    """Split text into chunks of ~chunk_size chars with overlap."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap   # step forward, leaving overlap
    return chunks

# Combine all pages into one string, then chunk it.
full_text = "\n".join(pypdf_pages)
chunks = chunk_text(full_text)
print("=" * 70)
print(f"PART B — split the paper into {len(chunks)} chunks.\n")

# Store chunks in Chroma. We also attach METADATA to each chunk — here,
# just a chunk number. In a real system you'd store page number, section,
# filename, etc. Metadata is what lets you build real citations later.
client = chromadb.PersistentClient(path="./chroma_db_week2")
collection = client.get_or_create_collection(name="radiotherapy_paper")

# Re-run protection (same idea as week 1): only add if empty.
if collection.count() == 0:
    collection.add(
        documents=chunks,
        ids=[f"chunk_{i}" for i in range(len(chunks))],
        metadatas=[{"chunk_number": i} for i in range(len(chunks))],
    )
    print(f"Stored {len(chunks)} chunks in Chroma.\n")
else:
    print(f"Collection already has {collection.count()} chunks — skipping add.\n")


# ======================================================================
# PART C: RETRIEVE (this is week 1, unchanged)
# ======================================================================
def retrieve(question, n_results=4):
    results = collection.query(query_texts=[question], n_results=n_results)
    # Pair each retrieved chunk with its metadata for use below.
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    return list(zip(docs, metas))


# ======================================================================
# PART D: GENERATE — hand retrieved chunks to Claude for a cited answer
# ======================================================================
# This is the new "G" in RAG. We build a prompt containing the retrieved
# chunks (each numbered as a Source), then ask Claude to answer ONLY from
# those chunks and cite which source it used. Answering only from supplied
# context is what makes this "grounded" — it sharply reduces made-up
# answers, because the model is told to rely on the documents, not its
# own memory.
import anthropic

llm = anthropic.Anthropic()   # reads ANTHROPIC_API_KEY from the environment

def answer_question(question):
    retrieved = retrieve(question)

    # Build a context block, labeling each chunk so Claude can cite it.
    context_block = ""
    for i, (doc, meta) in enumerate(retrieved, start=1):
        context_block += f"[Source {i} | chunk {meta['chunk_number']}]:\n{doc}\n\n"

    prompt = f"""You are a careful research assistant. Answer the question
using ONLY the sources provided below. If the answer is not in the sources,
say so plainly. After each claim, cite the source number(s) you used, like [Source 2].

SOURCES:
{context_block}

QUESTION: {question}

ANSWER:"""

    response = llm.messages.create(
        model="claude-sonnet-4-6",   # a strong, cost-effective model for RAG
        max_tokens=600,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text, retrieved


# ---- Try it ----
print("=" * 70)
print("PART D — full RAG answer from Claude:\n")

question = "How many planning steps did the guided agent need compared to the unguided agent?"
answer, sources_used = answer_question(question)

print(f"QUESTION: {question}\n")
print("CLAUDE'S GROUNDED ANSWER:")
print(answer)
print("\n" + "-" * 70)
print("Chunks that were retrieved and fed to Claude:")
for i, (doc, meta) in enumerate(sources_used, start=1):
    preview = doc[:120].replace("\n", " ")
    print(f"  [Source {i}] chunk {meta['chunk_number']}: {preview}...")


# ======================================================================
# NOW TRY THIS YOURSELF
# ======================================================================
# 1. Change `question` to other things the paper answers, e.g.:
#       "What LLM model did they use as the reasoning engine?"
#       "What were the three test scenarios?"
#       "What is the M2M framework and what problem does it solve?"
#
# 2. Ask something NOT in the paper (e.g. "What is the capital of France?")
#    and watch Claude correctly say the sources don't contain the answer.
#    That refusal is the grounding working — exactly what you want in RAG.
#
# 3. Notice the table question above: because pypdf flattened Table III,
#    Claude is reading the numbers from messy text. This is a live preview
#    of why week 5 (better chunking + table handling) matters.