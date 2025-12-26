
import pandas as pd

from ingest.schema import make_doc
from ingest.utils import (
    normalize_text,
    split_side_effects,
    build_side_effect_sentence,
)


def clean_drugs_com_side_effects(csv_path: str):
    """
    Adapter for drugs_side_effects_drugs_com.csv

    Rules:
    - Use generic_name as primary drug identity
    - Fallback to drug_name (brand) if generic is missing
    - Brand names are supporting context only
    - Produce only:
        * indication
        * side_effect
    """

    df = pd.read_csv(csv_path)
    docs = []

    for _, row in df.iterrows():
        # ---- DRUG IDENTITY (CRITICAL LOGIC) ----
        generic = normalize_text(row.get("generic_name"))
        brand_primary = normalize_text(row.get("drug_name"))

        drug = generic if generic else brand_primary
        if not drug:
            continue

        # ---- BRAND CONTEXT ----
        brands = normalize_text(row.get("brand_names"))

        # ---- INDICATION ----
        condition = normalize_text(row.get("medical_condition"))
        if condition:
            text = f"{drug} is used for treating {condition}."
            if brands:
                text += f" Brand names include {brands}."

            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="indication",
                    text=text,
                    source="Drugs.com"
                )
            )

        # ---- SIDE EFFECTS ----
        raw_effects = row.get("side_effects")
        effects = split_side_effects(raw_effects)
        side_text = build_side_effect_sentence(drug, effects)

        if side_text:
            if brands:
                side_text += f" Brand names include {brands}."

            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="side_effect",
                    text=side_text,
                    source="Drugs.com"
                )
            )

    return docs
