from ingest.merge import merge_and_deduplicate, write_jsonl

# CSV adapters
from ingest.adapters.medicine_details import clean_medicine_details
from ingest.adapters.drug_interactions import clean_drug_interactions
from ingest.adapters.drugbank_clean import clean_drugbank_clean
from ingest.adapters.drugs_com_side_effects import clean_drugs_com_side_effects
from ingest.adapters.medicine_dataset import clean_medicine_dataset

# JSONL adapters
from ingest.adapters.json_descriptions import clean_json_descriptions
from ingest.adapters.json_indications import clean_json_indications
from ingest.adapters.json_interactions import clean_json_interactions


def run_merge():
    docs = []

    # ---- CSV SOURCES ----
    docs.extend(clean_medicine_details("data/raw/Medicine_Details.csv"))
    docs.extend(clean_drug_interactions("data/raw/db_drug_interactions.csv"))
    docs.extend(clean_drugbank_clean("data/raw/drugbank_clean.csv"))
    docs.extend(clean_drugs_com_side_effects("data/raw/drugs_side_effects_drugs_com.csv"))
    docs.extend(clean_medicine_dataset("data/raw/medicine_dataset.csv"))

    # ---- JSONL SOURCES ----
    docs.extend(clean_json_descriptions("data/raw/drug_descriptions.jsonl"))
    docs.extend(clean_json_indications("data/raw/drug_indications.jsonl"))
    docs.extend(clean_json_interactions("data/raw/drug_interactions.jsonl"))

    print("Total docs before dedup:", len(docs))

    final_docs = merge_and_deduplicate(docs)

    print("Total docs after dedup:", len(final_docs))

    write_jsonl(final_docs, "data/final/knowledge_base.jsonl")
    print("Final knowledge base written.")


if __name__ == "__main__":
    run_merge()
