from ingest.adapters.json_indications import clean_json_indications

JSONL_PATH = "data/raw/drug_indications.jsonl"

docs = clean_json_indications(JSONL_PATH)

print("Total indication docs:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
