from retrieval.full_retrieval_pipeline import retrieve

query = "is lepirudin interact with Warfarin?"

results = retrieve(query, top_k=5)

for ktype, docs in results.items():
    print(f"\n===== {ktype.upper()} =====")
    for i, d in enumerate(docs, 1):
        print(f"{i}. {d['text']}")
