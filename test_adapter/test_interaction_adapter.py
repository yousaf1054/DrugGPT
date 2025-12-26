from ingest.adapters.drug_interactions import clean_drug_interactions

CSV_PATH = "data/raw/db_drug_interactions.csv"

docs = clean_drug_interactions(CSV_PATH)

print("Total interaction docs:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
