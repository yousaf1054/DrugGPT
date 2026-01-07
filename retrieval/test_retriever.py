from retrieval.index_loader import load_knowledge_base
from retrieval.retriever import retrieve_from_index

# ✅ IMPORTANT: use raw string for Windows paths
INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"

# --------------------------------------------------
# Load all FAISS indices into memory
# --------------------------------------------------
KB = load_knowledge_base(INDEX_ROOT)

# --------------------------------------------------
# Test query
# --------------------------------------------------
query = "What is lupdrium used for?"

# --------------------------------------------------
# Select the INDICATION knowledge base
# KB["indication"] returns a TUPLE -> (index, metadata)
# --------------------------------------------------
ind_index, ind_meta = KB["indication"]

# --------------------------------------------------
# Run retrieval
# --------------------------------------------------
results = retrieve_from_index(git status
