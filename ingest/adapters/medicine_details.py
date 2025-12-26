import pandas as pd

from ingest.schema import make_doc
from ingest.utils import (
    normalize_text,
    split_side_effects,
    build_side_effect_sentence
)


def clean_medicine_details(csv_path: str):
    """
    Adapter for Medicine_Details.csv

    Extracts:
    - indication (Uses column)
    - side_effect (Side_effects column)

    Returns:
        List[dict] in canonical schema
    """

    df = pd.read_csv(csv_path)
    docs = []

    for _, row in df.iterrows():
        # ---- DRUG NAME ----
        drug = normalize_text(row.get("Medicine Name"))
        if not drug:
            continue

        # ---- INDICATION / USES ----
        uses = normalize_text(row.get("Uses"))
        if uses:
            text = f"{drug} is used for {uses}."
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="indication",
                    text=text,
                    source="DrugBank"
                )
            )

        # ---- SIDE EFFECTS ----
        raw_effects = row.get("Side_effects")
        effects = split_side_effects(raw_effects)
        side_text = build_side_effect_sentence(drug, effects)

        if side_text:
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="side_effect",
                    text=side_text,
                    source="DrugBank"
                )
            )

    return docs