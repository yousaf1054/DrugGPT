# drug_extractor.py

import re


def extract_drug_names(text: str):
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    # heuristic: drug names usually > 4 chars
    return [t for t in tokens if len(t) > 4]
