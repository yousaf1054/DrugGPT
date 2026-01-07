import json

from ingest.schema import make_doc
from ingest.utils import normalize_text


def clean_json_interactions(jsonl_path: str):
    """
    Adapter for drug_interactions.jsonl (DrugBank)

    Each line:
    {
        "drug_name": "...",
        "interactions": [
            {
                "interacting_drug": "...",
                "interaction_description": "..."
            }
        ]
    }

    Produces:
    - one 'interaction' document per interacting drug
    """

    docs = []

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue

            record = json.loads(line)

            drug = normalize_text(record.get("drug_name"))
            interactions = record.get("interactions", [])

            if not drug or not isinstance(interactions, list):
                continue

            for inter in interactions:
                other = normalize_text(inter.get("interacting_drug"))
                description = normalize_text(inter.get("interaction_description"))

                if not other or not description:
                    continue

                text = f"{drug} interacts with {other}. {description}"

                docs.append(
                    make_doc(
                        drug=drug,
                        knowledge_type="interaction",
                        text=text,
                        source="DrugBank"
                    )
                )

    return docs
