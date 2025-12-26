from ingest.adapters.medicine_details import clean_medicine_details

CSV_PATH = "data/raw/Medicine_Details.csv"

docs = clean_medicine_details(CSV_PATH)

print("Total documents generated:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
