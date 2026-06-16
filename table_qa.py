"""
TABLE QA CAPSTONE — reading numbers out of an imperfectly-extracted table
=========================================================================
This closes the loop on your original question: "how can a table inside a
PDF be used after extraction?"

The pattern you discovered today:
    imperfect extraction  +  LLM reasoning  =  correct answers

Step 1: pull Table III's text with the pdfplumber strategy that worked
        (vertical=text, horizontal=text).
Step 2: hand that text to Claude and ask questions that require reading
        specific cells AND comparing/calculating across them.

Run:  python table_qa.py
"""

import pdfplumber
import anthropic
from dotenv import load_dotenv

load_dotenv()

PDF_PATH = "2606_00922v1.pdf"
PAGE = 8  # Table III lives here


# ----------------------------------------------------------------------
# STEP 1: Extract the table region as text
# ----------------------------------------------------------------------
# We use plain text extraction (cleaner than pypdf for this PDF) and then
# keep only the lines that look like the table — from the TABLE III header
# down through the three data rows. This is a simple, practical way to
# "crop" to the table without fancy tooling.
def get_table_text(path, page_number):
    with pdfplumber.open(path) as pdf:
        page = pdf.pages[page_number - 1]
        full = page.extract_text()

    lines = full.split("\n")
    keep = []
    capture = False
    for line in lines:
        if "TABLEIII" in line.replace("", ""):
            capture = True
        if capture:
            keep.append(line)
        # Stop once we hit the figure captions after the table.
        if capture and line.replace(" ", "").startswith("Fig.5"):
            keep.pop()  # drop the Fig.5 line itself
            break
    return "\n".join(keep)


table_text = get_table_text(PDF_PATH, PAGE)
print("=" * 70)
print("Extracted Table III text being sent to Claude:")
print("-" * 70)
print(table_text)
print("=" * 70)


# ----------------------------------------------------------------------
# STEP 2: Ask Claude questions about the table
# ----------------------------------------------------------------------
llm = anthropic.Anthropic()

def ask_about_table(question, table):
    prompt = f"""Here is a table extracted from a research paper. The
extraction is imperfect — words may have lost their spaces, and the
multi-level column headers are slightly jumbled. Use your judgment to
interpret the structure correctly.

For context, the columns are:
Scenario | Planning Cases | Initial Score | Final Score (w/o Guidance) |
Final Score (w/ Guidance) | Max Score | Planning Steps (w/o Guidance) |
Planning Steps (w/ Guidance)

TABLE:
{table}

QUESTION: {question} python -c "import sys; print(sys.executable)

Answer using only the table. Show your reasoning if any calculation is needed."""

    response = llm.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=500,
        messages=[{"role": "user", "content": prompt}],
    )
    return response.content[0].text


# A few questions of increasing difficulty:
questions = [
    "How many planning steps did the guided agent need in scenario 3?",
    "Which scenario showed the biggest reduction in planning steps when guidance was added? Calculate the difference for each.",
    "In which scenario did the unguided agent's final score actually get WORSE than its initial score?",
]

for q in questions:
    print(f"\nQUESTION: {q}")
    print("-" * 70)
    print(ask_about_table(q, table_text))
    print("=" * 70)


# ----------------------------------------------------------------------
# WHAT TO NOTICE
# ----------------------------------------------------------------------
# 1. Q1 is simple lookup — Claude reads one cell (5.3±2.9).
# 2. Q2 requires reading SIX cells and subtracting — watch it compute
#    scenario 3's drop (20.0 -> 5.3, the biggest) despite the messy text.
# 3. Q3 requires comparing initial vs final across rows — the answer is
#    scenario 3 (2.5 -> 2.2). This is reasoning, not just retrieval.
#
# This is the capstone insight: you don't always need PERFECT table
# extraction. "Good enough" text plus a capable LLM gives correct answers.
# That's a pattern real production systems lean on heavily.