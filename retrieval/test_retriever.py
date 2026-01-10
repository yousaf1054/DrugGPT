# test_retriever.py

from retrieval.full_retrieval_pipeline import retrieve

query = input("Enter query: ")

results = retrieve(query)

for intent, docs in results.items():
    print(f"\n=== {intent.upper()} ===")
    for i, d in enumerate(docs, 1):
        print(f"{i}. {d['text']}")