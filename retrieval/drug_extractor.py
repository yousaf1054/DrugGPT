import json
import subprocess
import re

ALLOWED_ENTITY_TYPES = {"drug", "food", "substance"}

class DrugExtractorAgent:
    """
    LLM-based entity extractor for drugs and food/substances.
    Uses Ollama locally.
    """

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name

    def extract(self, query: str) -> list[str]:
        prompt = f"""
You are a medical entity extraction assistant.

Task:
- Extract ONLY drug names and food/drink/substance items from the user query.
- Ignore normal words, verbs, adjectives, and vague terms.
- Do NOT include symptoms, conditions, or actions.
- Do NOT guess or invent entities.

Allowed entity types:
- drug
- food
- substance

Output rules:
- Output VALID JSON only.
- Use lowercase.
- If no entities are found, return an empty list.
- Do NOT include explanations.

Output format:
{{
  "entities": [
    {{
      "name": "entity_name",
      "type": "drug | food | substance"
    }}
  ]
}}

User query:
"{query}"
"""

        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=20
            )

            raw = result.stdout.strip()

            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                return []

            data = json.loads(match.group())

            entities = []
            for e in data.get("entities", []):
                name = e.get("name", "").strip().lower()
                etype = e.get("type", "").strip().lower()

                if name and etype in ALLOWED_ENTITY_TYPES:
                    entities.append(name)

            # Deduplicate, preserve order
            seen = set()
            final = []
            for e in entities:
                if e not in seen:
                    seen.add(e)
                    final.append(e)

            return final

        except Exception:
            return []
