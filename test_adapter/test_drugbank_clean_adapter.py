from ingest.adapters.drugbank_clean import clean_drugbank_clean

CSV_PATH = "data/raw/drugbank_clean.csv"

docs = clean_drugbank_clean(CSV_PATH)

print("Total docs:", len(docs))

for i, doc in enumerate(docs[:6]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
