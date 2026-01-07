import json

from ingest.schema import make_doc
from ingest.utils import normalize_text


def clean_json_indications(jsonl_path: str):
    """
    Adapter for drug_indications.jsonl (DrugBank)

    Each line:
    {
        "drug_name": "...",
        "indication": "..."
    }

    Produces:
    - one 'indication' knowledge document per drug
    """

    docs = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            drug = normalize_text(record.get("drug_name"))
            indication = normalize_text(record.get("indication"))

            if not drug or not indication:
                continue

            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="indication",
                    text=f"{drug} is indicated for {indication}",
                    source="DrugBank"
                )
            )

    return docs
