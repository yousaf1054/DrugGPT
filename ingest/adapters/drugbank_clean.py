import pandas as pd

from ingest.schema import make_doc
from ingest.utils import normalize_text


def clean_drugbank_clean(csv_path: str):
    """
    Adapter for drugbank_clean.csv

    Extracts:
    - description
    - indication
    - food interactions

    Returns:
        List[dict] in canonical schema
    """

    df = pd.read_csv(csv_path)
    docs = []

    for _, row in df.iterrows():
        drug = normalize_text(row.get("name"))
        if not drug:
            continue

        # ---- DESCRIPTION ----
        description = normalize_text(row.get("description"))
        if description:
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="description",
                    text=f"{drug}. {description}",
                    source="DrugBank"
                )
            )

        # ---- INDICATION ----
        indication = normalize_text(row.get("indication"))
        if indication:
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="indication",
                    text=f"{drug} is indicated for {indication}.",
                    source="DrugBank"
                )
            )

        # ---- FOOD INTERACTIONS ----
        food = normalize_text(row.get("food-interactions"))
        if food:
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="food_interaction",
                    text=f"Food interactions of {drug}: {food}.",
                    source="DrugBank"
                )
            )

    return docs
