import hashlib

ALLOWED_KNOWLEDGE_TYPES = {
    "indication",
    "description",
    "food_interaction",
    "side_effect",
    "interaction",
    "contraindication",
    "dosage"
}

def stable_id(drug: str, knowledge_type: str, text: str) -> str:
    base = f"{drug}|{knowledge_type}|{text}"
    return hashlib.md5(base.encode("utf-8")).hexdigest()

def make_doc(drug, knowledge_type, text, source):
    if not all([drug, knowledge_type, text, source]):
        raise ValueError("Missing required fields")

    if knowledge_type not in ALLOWED_KNOWLEDGE_TYPES:
        raise ValueError(f"Invalid knowledge type: {knowledge_type}")

    return {
        "id": stable_id(drug, knowledge_type, text),
        "text": text,
        "metadata": {
            "drug": drug,
            "knowledge_type": knowledge_type,
            "source": source
        }
    }
