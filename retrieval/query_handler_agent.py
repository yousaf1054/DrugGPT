import json
import subprocess
import re

ALLOWED_INTENTS = [
    "interaction",
    "food_interaction",
    "side_effect",
    "indication",
    "description"
]

class QueryHandlerAgent:
    """
    LLM-based query understanding agent.
    Responsibilities:
    - Query decomposition
    - Intent detection
    """

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name

    def analyze(self, query: str) -> dict:
        prompt = f"""
You are a Query Analyzer for a Medical Drug Question-Answering (QA) system.

Your tasks:
1) Decompose the user query into minimal, atomic sub-queries.
2) Detect ALL  intents for the query from the allowed intent list.
3) first detect entity in the query such as drugs and food items
Critical rules:
- The intent must be decide based on the definition gave.(strict foccus it)
- Output MUST be valid JSON only (no markdown, no text, no explanation).
- Always output BOTH keys: "sub_queries"(if needed) and "intents".
- Use ONLY intents from ALLOWED_INTENTS (no new intent labels).
- If no intent matches, return an empty list for "intents".
- Preserve drug names and medical entities exactly as written.
- Do NOT invent patient information or assume missing context.
Allowed intents (MUST choose only from this list):
{ALLOWED_INTENTS}

Intent definitions (use these strictly):
- "description":
  The user asks general information about a drug, such as:
  what it is, what it does, how it works, class, mechanism, general explanation,
  or non-specific questions like "tell me about X".

- "indication":
  The user asks what conditions a drug treats or when it should be used, such as:
  "What is X used for?", "Does X treat Y?", "When do doctors prescribe X?".

- "interaction":
  The user asks about interaction between two drugs or drug + supplement, such as:
  "Can I take X with Y?", "Is it safe to combine X and Y?",
  or anything about contraindicated combinations with another medicine.

- "food_interaction":
  The user asks about interaction between a drug and food/drink/substances, such as:
  alcohol, milk, caffeine, grapefruit, smoking, herbal drinks, diet-related questions,
  fasting, or "with/without food".

- "side_effect":
  The user asks about adverse effects, risks, warnings, harm, or symptoms caused by a drug, such as:
  "What are side effects of X?", "Can X cause dizziness?", "Is nausea normal with X?"

Decomposition rules: only if the query have multi intent
- Split multi-part queries into separate sub-queries.
- Each sub-query should represent ONE clear information need.
- For ambiguity that affects safety/accuracy, add ONE clarification sub-query.
- Keep sub-queries short and medically meaningful.

Output format (strict):
{{
  "sub_queries": ["..."],
  "intents": ["..."]
}}

Now analyze this user QUERY:
"{query}"
"""


        try:
            result = subprocess.run(
              ["ollama", "run", self.model_name],
              input=prompt,
              capture_output=True,
              text=True,
              encoding="utf-8",
              errors="ignore",   # 🔥 prevents UnicodeDecodeError
              timeout=20
            )


            raw = result.stdout.strip()

            # robust JSON extraction
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if not match:
                raise ValueError(f"No JSON found in model output: {raw[:500]}")

            data = json.loads(match.group())

            intents = [i for i in data.get("intents", []) if i in ALLOWED_INTENTS]
            sub_queries = [q.strip() for q in data.get("sub_queries", []) if isinstance(q, str) and q.strip()]

            return {
                "intents": intents,
                "sub_queries": sub_queries
            }

        except Exception:
            # HARD fallback: deterministic
            return {
                "intents": ["description"],
                "sub_queries": [query.lower()]
            }