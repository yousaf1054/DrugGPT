from retrieval.index_loader import load_knowledge_base

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"


KB = load_knowledge_base(INDEX_ROOT)

print(KB.keys())
print(len(KB["interaction"]))
