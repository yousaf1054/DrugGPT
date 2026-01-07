from ingest.adapters.json_descriptions import clean_json_descriptions

JSONL_PATH = "data/raw/drug_descriptions.jsonl"

docs = clean_json_descriptions(JSONL_PATH)

print("Total description docs:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
