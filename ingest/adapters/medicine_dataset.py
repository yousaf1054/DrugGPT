import pandas as pd

from ingest.schema import make_doc
from ingest.utils import normalize_text, build_side_effect_sentence


def collect_prefixed_values(row, prefix):
    """
    Collect values from columns like prefix0, prefix1, prefix2...
    """
    values = []
    for col, val in row.items():
        if col.startswith(prefix) and pd.notna(val):
            text = normalize_text(val)
            if text:
                values.append(text)
    return values


def clean_medicine_dataset(csv_path: str):
    """
    Adapter for medicine_dataset.csv

    Extracts:
    - indication (use*)
    - side_effect (sideEffect*)

    Uses substitute* as supporting context only.
    """

    df = pd.read_csv(csv_path)
    docs = []

    for _, row in df.iterrows():
        drug = normalize_text(row.get("name"))
        if not drug:
            continue

        # ---- USES / INDICATIONS ----
        uses = collect_prefixed_values(row, "use")
        if uses:
            text = f"{drug} is used for " + ", ".join(uses) + "."
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="indication",
                    text=text,
                    source="MedicineDataset"
                )
            )

        # ---- SIDE EFFECTS ----
        side_effects = collect_prefixed_values(row, "sideEffect")
        side_text = build_side_effect_sentence(drug, side_effects)
        if side_text:
            docs.append(
                make_doc(
                    drug=drug,
                    knowledge_type="side_effect",
                    text=side_text,
                    source="MedicineDataset"
                )
            )

    return docs
