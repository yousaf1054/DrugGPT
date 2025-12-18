import re
import pandas as pd

def normalize_text(text):
    if pd.isna(text):
        return None
    text = str(text).strip()
    if len(text) < 3:
        return None
    return text.lower()

def split_side_effects(text):
    if not text or not isinstance(text, str):
        return []

    # CSV has space-separated capitalized phrases
    parts = re.findall(
        r"[A-Z][a-z]+(?:\s+(?:of|in|with|and|the|for|to|[a-z]+))*",
        text
    )

    return [p.lower().strip() for p in parts if len(p.strip()) > 2]

def build_side_effect_sentence(drug, effects):
    if not effects:
        return None

    if len(effects) == 1:
        return f"Side effects of {drug} include {effects[0]}."

    return (
        f"Side effects of {drug} include "
        + ", ".join(effects[:-1])
        + ", and "
        + effects[-1]
        + "."
    )
