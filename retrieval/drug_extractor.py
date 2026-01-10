import re

STOPWORDS = {
    "interact", "interaction", "with", "take", "safe", "does",
    "can", "what", "are", "and", "drink", "eating", "using"
}

def extract_drug_names(text: str) -> list[str]:
    tokens = re.findall(r"[a-zA-Z]+", text.lower())
    drugs = [t for t in tokens if len(t) > 4 and t not in STOPWORDS]

    seen = set()
    result = []
    for d in drugs:
        if d not in seen:
            seen.add(d)
            result.append(d)

    return result
