from ingest.adapters.medicine_dataset import clean_medicine_dataset

CSV_PATH = "data/raw/medicine_dataset.csv"

docs = clean_medicine_dataset(CSV_PATH)

print("Total docs:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
