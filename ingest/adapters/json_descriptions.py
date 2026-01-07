import json

from ingest.schema import make_doc
from ingest.utils import normalize_text


def clean_json_descriptions(jsonl_path: str):
    """
    Adapter for drug_descriptions.jsonl (DrugBank)

    Each line:
    {
        "drug_name": "...",
        "description": "..."
    }

    Produces:
    - one 'description' knowledge document per drug
    """

    docs = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            drug = normalize_text(record.get("drug_name"))
            description = normalize_text(record.get("description"))

            if not drug or not description:
                continue

            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="description",
                    text=f"{drug}. {description}",
                    source="DrugBank"
                )
            )

    return docs
