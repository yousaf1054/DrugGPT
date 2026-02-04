import subprocess

class QueryRewriterAgent:
    """
    Rewrites vague user queries to explicitly include the detected drug name.
    Used ONLY when the drug comes from image OCR.
    """

    def __init__(self, model_name="llama3.2:latest"):
        self.model_name = model_name

    def rewrite(self, user_query: str, drug: str) -> str:
        prompt = f"""
Rewrite the user query so that it explicitly mentions the drug name.

Rules:
- Preserve the original intent.
- Do NOT add medical facts.
- Keep it short and natural.
- Output ONLY the rewritten query (no explanation).

User query:
"{user_query}"

Detected drug:
"{drug}"

Rewritten query:
"""

        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=15
            )

            rewritten = result.stdout.strip()

            # Hard safety fallback
            if drug.lower() not in rewritten.lower():
                return f"{user_query} about {drug}"

            return rewritten

        except Exception:
            return f"{user_query} about {drug}" 