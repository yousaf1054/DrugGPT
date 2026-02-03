import json
import subprocess
import re

ALLOWED_ENTITY_TYPES = {"drug", "food", "substance"}

INVALID_ENTITIES = {
    "this drug", "that drug",
    "this medicine", "that medicine",
    "medicine", "drug"
}

# --------------------------------------------------
# PROMPT TEMPLATES
# --------------------------------------------------

TEXT_ONLY_EXTRACTION_PROMPT = """
You are an entity extractor for a medical QA system.

Extract ONLY drug, food, or substance names that are EXPLICITLY mentioned in the query.
DO NOT infer or guess missing entities.
Ignore vague references like "this drug", "that tablet", "it", "medicine".

Rules:
- Extract ONLY entities of type: drug, food, substance
- Do NOT hallucinate or invent entities
- If no valid entity is found, return an empty list

Output VALID JSON only (no markdown, no explanation).

Format:
{{ "entities": [{{"name": "x", "type": "drug"}}] }}

Query:
"{query}"
"""

IMAGE_AWARE_EXTRACTION_PROMPT = """
You are an entity extractor for a medical QA system.

The user uploaded an image. OCR detected these candidate drug/substance names:
{ocr_candidates}

Your tasks:
1) Validate and select relevant entities from the OCR list above.
2) Extract additional entities from the user query ONLY if explicitly mentioned.
3) NEVER invent new entities not present in OCR list or query.
4) Ignore vague references like "this drug", "that tablet", "it", "medicine".

Rules:
- Extract ONLY entities of type: drug, food, substance
- Prefer OCR candidates as ground-truth names
- Do NOT hallucinate or infer missing entities
- If no valid entity is found, return an empty list

Output VALID JSON only (no markdown, no explanation).

Format:
{{ "entities": [{{"name": "x", "type": "drug"}}] }}

Query:
"{query}"
"""


class DrugExtractorAgent:
    """
    LLM-based entity extractor for text queries.
    Supports two modes:
    1) Text-only: extracts entities from query text
    2) Text + Image: validates OCR candidates and extracts from query
    """

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name

    def extract(self, query: str, image_entities=None) -> list[str]:
        text_entities = []

        # --------------------------------------------------
        # MODE SELECTION: Text-only vs Text+Image
        # --------------------------------------------------
        if image_entities and len(image_entities) > 0:
            # CASE 2: TEXT + IMAGE INPUT
            ocr_candidates = ", ".join(image_entities)
            prompt = IMAGE_AWARE_EXTRACTION_PROMPT.format(
                ocr_candidates=ocr_candidates,
                query=query
            )
        else:
            # CASE 1: TEXT-ONLY INPUT
            prompt = TEXT_ONLY_EXTRACTION_PROMPT.format(query=query)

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
            if match:
                data = json.loads(match.group())
                for e in data.get("entities", []):
                    name = e.get("name", "").strip().lower()
                    etype = e.get("type", "").strip().lower()
                    if name and etype in ALLOWED_ENTITY_TYPES:
                        text_entities.append(name)

        except Exception:
            # Fallback: if LLM fails and we have OCR candidates, use them
            if image_entities:
                text_entities = list(image_entities)

        # --------------------------------------------------
        # MERGE & DEDUPLICATE
        # --------------------------------------------------
        # For IMAGE mode: trust only LLM-validated entities (text_entities)
        # The LLM has already validated OCR candidates, so we don't add raw OCR again
        # For TEXT-ONLY mode: text_entities contains query-extracted entities
        merged = text_entities

        # Deduplicate + remove invalid placeholders
        final = []
        seen = set()
        for e in merged:
            if e not in seen and e not in INVALID_ENTITIES:
                seen.add(e)
                final.append(e)

        return final
