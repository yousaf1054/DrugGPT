import json
import subprocess
import re

ALLOWED_ENTITY_TYPES = {"drug", "food", "substance"}

INVALID_ENTITIES = {
    "this drug", "that drug",
    "this medicine", "that medicine",
    "medicine", "drug"
}

class DrugExtractorAgent:
    """
    LLM-based entity extractor for text queries.
    """

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name

    def extract(self, query: str, image_entities=None) -> list[str]:
        text_entities = []

        prompt = f"""
Extract ONLY drug, food, or substance names from the query.
Ignore vague references like "this drug".

Output VALID JSON only.

Format:
{{ "entities": [{{"name": "x", "type": "drug"}}] }}

Query:
"{query}"
"""

        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=prompt,
                capture_output=True,
                text=True,
                timeout=20
            )

            raw = result.stdout.strip()
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                data = json.loads(match.group())
                for e in data.get("entities", []):
                    name = e.get("name", "").strip().lower()
                    etype = e.get("type", "").strip().lower()
                    if name and etype in ALLOWED_ENTITY_TYPES:
                        text_entities.append(name)

        except Exception:
            pass

        merged = []
        if image_entities:
            merged.extend(image_entities)
        merged.extend(text_entities)

        # Deduplicate + remove invalid placeholders
        final = []
        seen = set()
        for e in merged:
            if e not in seen and e not in INVALID_ENTITIES:
                seen.add(e)
                final.append(e)

        return final
