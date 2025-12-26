from ingest.adapters.drugs_com_side_effects import clean_drugs_com_side_effects

CSV_PATH = "data/raw/drugs_side_effects_drugs_com.csv"

docs = clean_drugs_com_side_effects(CSV_PATH)

print("Total docs:", len(docs))

for i, doc in enumerate(docs[:3]):
    print(f"\n--- DOC {i+1} ---")
    print(doc)
