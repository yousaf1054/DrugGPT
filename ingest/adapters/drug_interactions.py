import pandas as pd

from ingest.schema import make_doc
from ingest.utils import normalize_text


def clean_drug_interactions(csv_path: str):
    """
    Adapter for db_drug_interactions.csv

    Extracts:
    - drug-drug interaction facts

    Returns:
        List[dict] in canonical schema
    """

    df = pd.read_csv(csv_path)
    docs = []

    for _, row in df.iterrows():
        drug1 = normalize_text(row.get("Drug 1"))
        drug2 = normalize_text(row.get("Drug 2"))
        description = normalize_text(row.get("Interaction Description"))

        if not drug1 or not drug2 or not description:
            continue

        text = f"{drug1} interacts with {drug2}. {description}"

        docs.append(
            make_doc(
                drug=drug1,
                knowledge_type="interaction",
                text=text,
                source="DrugBank"
            )
        )

    return docs
