# retrieval/interaction_filter.py

def interaction_involves_all_drugs(doc_text: str, drugs: list) -> bool:
    """
    Return True only if ALL drugs appear in the interaction text.
    """
    text = doc_text.lower()
    return all(drug in text for drug in drugs)
