# retrieval/drug_extractor.py

import re

# Minimal stopwords for drug-interaction queries
STOPWORDS = {
    "interact", "interaction", "with", "take", "safe",
    "does", "is", "can", "what", "are", "the", "and",
    "combine", "combined", "together", "using"
}


def extract_drug_names(text: str):
    """
    Extract candidate drug names from a query.
    Deterministic, fast, safe for routing/filtering.
    """
    tokens = re.findall(r"[a-zA-Z]+", text.lower())

    drugs = [
        t for t in tokens
        if len(t) > 4 and t not in STOPWORDS
    ]

    # de-duplicate while preserving order
    seen = set()
    unique = []
    for d in drugs:
        if d not in seen:
            seen.add(d)
            unique.append(d)

    return unique