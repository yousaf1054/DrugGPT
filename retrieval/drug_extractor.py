# drug_extractor.py

import re


def extract_drug_names(text: str):
    """
    Extracts ALL potential drug names from a query.
    Deterministic and lightweight.

    NOTE:
    - This is a heuristic extractor
    - Good enough for routing + filtering
    """
    tokens = re.findall(r"[a-zA-Z]+", text.lower())

    # Heuristic: drug names are usually > 4 characters
    drugs = [t for t in tokens if len(t) > 4]

    # Remove duplicates while preserving order
    seen = set()
    unique_drugs = []
    for d in drugs:
        if d not in seen:
            seen.add(d)
            unique_drugs.append(d)

    return unique_drugs
