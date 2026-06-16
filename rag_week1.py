import chromadb

# 1. Create a persistent client so your data survives restarts
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create (or reuse) a collection — like a table for your vectors
collection = client.get_or_create_collection(name="science_papers")

# 3. Your ~20 documents. These are placeholder abstracts —
#    swap in real ones from PubMed or arXiv as you go.
documents = [
    "CRISPR-Cas9 is a genome editing tool that allows precise modification of DNA sequences in living cells.",
    "mRNA vaccines work by instructing cells to produce a protein that triggers an immune response.",
    "Photosynthesis converts light energy into chemical energy stored in glucose within plant chloroplasts.",
    "Transformer neural networks use self-attention to model relationships between tokens in a sequence.",
    "The gut microbiome influences immune function, metabolism, and even neurological health.",
    "Dark matter does not emit light but its gravitational effects are observable in galaxy rotation curves.",
    "Telomeres are protective caps on chromosomes that shorten with each cell division.",
    "Quantum entanglement links particles so the state of one instantly correlates with another.",
    "Antibiotic resistance arises when bacteria evolve mechanisms to survive drug exposure.",
    "Neural plasticity allows the brain to reorganize connections in response to learning and injury.",
    "Mitochondria generate ATP through oxidative phosphorylation, powering most cellular processes.",
    "Climate models predict warming trends based on greenhouse gas concentration scenarios.",
    "Stem cells can differentiate into specialized cell types and are used in regenerative medicine.",
    "Black holes have gravitational fields so strong that not even light can escape their event horizon.",
    "Protein folding determines a molecule's three-dimensional structure and biological function.",
    "Reinforcement learning trains agents to maximize reward through trial-and-error interaction.",
    "The immune system distinguishes self from non-self to target pathogens while sparing host tissue.",
    "Plate tectonics describes the movement of large sections of Earth's lithosphere over time.",
    "Epigenetic changes alter gene expression without changing the underlying DNA sequence.",
    "Superconductors conduct electricity with zero resistance below a critical temperature.",
]

# Each document needs a unique ID
ids = [f"doc_{i}" for i in range(len(documents))]

# 4. Add them — Chroma embeds the text automatically with its built-in model
collection.add(documents=documents, ids=ids)

print(f"Collection now has {collection.count()} documents.\n")

# 5. Query it — ask a question and see the most relevant chunks
queryList = ["How does gene editing work?",
            "what powers a living cell?",
            "how do machines learn from data?",
            "what is at the center of a galaxy?"]

for d in documents: 
    print(d)
    
print(f"=======================\n")


for query in queryList:

    results = collection.query(query_texts=[query], n_results=3)
    print(f"Query: {query}\n")
    print("Top matches:")
    for doc in results["documents"][0]:
        print(f"  - {doc}")
    print(f"===========\n")