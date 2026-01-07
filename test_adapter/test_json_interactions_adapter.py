from ingest.adapters.json_interactions import clean_json_interactions

JSONL_PATH = "data/raw/drug_interactions.jsonl"

docs = clean_json_interactions(JSONL_PATH)

print("Total interaction docs:", len(docs))

for i, doc in enumerate(docs[:10]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
