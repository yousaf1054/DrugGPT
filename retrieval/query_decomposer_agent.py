"""
Query Decomposer Agent
======================
LLM-based decomposition for multi-drug/multi-intent queries.

This agent breaks complex queries into atomic sub-queries, each targeting
ONE drug + ONE intent, enabling parallel retrieval with proper filtering.

Examples:
  Input:  "What are the uses of paracetamol and does it interact with aspirin?"
  Output: [
      {"sub_query": "What are the uses of paracetamol?", "drug": "paracetamol", "intent": "indication"},
      {"sub_query": "Does paracetamol interact with aspirin?", "drugs": ["paracetamol", "aspirin"], "intent": "interaction"}
  ]
"""

import json
import subprocess
import re
from typing import List, Dict, Any


ALLOWED_INTENTS = [
    "interaction",
    "food_interaction",
    "side_effect",
    "indication",
    "description"
]


class QueryDecomposerAgent:
    """
    Decomposes complex multi-drug/multi-intent queries into atomic sub-queries.
    Each sub-query targets one specific information need.
    """

    def __init__(self, model_name: str = "llama3.2:latest"):
        self.model_name = model_name

    def decompose(self, query: str, drugs: List[str], intents: List[str]) -> List[Dict[str, Any]]:
        """
        Decompose a query into atomic sub-queries.

        Args:
            query: Original user query
            drugs: List of drugs extracted from the query
            intents: List of intents detected in the query

        Returns:
            List of sub-query objects, each containing:
            - sub_query: The atomic query string
            - drug: Primary drug for this sub-query (for filtering)
            - drugs: All drugs involved (for interaction queries)
            - intent: The intent type for this sub-query
        """
        # ================================================
        # CASE A: Single drug, single intent → No decomposition
        # ================================================
        if len(drugs) == 1 and len(intents) == 1:
            return [{
                "sub_query": query,
                "drug": drugs[0],
                "drugs": drugs,
                "intent": intents[0]
            }]

        # ================================================
        # CASE E1: Interaction with 2+ drugs → No decomposition
        # (Interaction queries need ALL drugs together)
        # ================================================
        if intents == ["interaction"] and len(drugs) >= 2:
            return [{
                "sub_query": query,
                "drug": drugs[0],
                "drugs": drugs,
                "intent": "interaction"
            }]

        # ================================================
        # CASE E2: Food interaction → No decomposition
        # ================================================
        if intents == ["food_interaction"]:
            return [{
                "sub_query": query,
                "drug": drugs[0],
                "drugs": drugs,
                "intent": "food_interaction"
            }]

        # ================================================
        # COMPLEX CASES: Use LLM for intelligent decomposition
        # - Multiple drugs with same intent
        # - Multiple intents
        # - Mixed intent-drug combinations
        # ================================================
        return self._llm_decompose(query, drugs, intents)

    def _llm_decompose(self, query: str, drugs: List[str], intents: List[str]) -> List[Dict[str, Any]]:
        """Use LLM to intelligently decompose complex queries."""

        prompt = f"""
You are a Query Decomposer for a Medical Drug QA system.

Your task: Break down a complex query into ATOMIC sub-queries.
Each sub-query should target ONE specific information need.

CRITICAL RULES:
1. Output MUST be valid JSON only (no markdown, no explanation)
2. Each sub-query must have exactly ONE intent from: {ALLOWED_INTENTS}
3. For "interaction" intent: include ALL drugs involved in the interaction
4. For other intents: target ONE drug per sub-query
5. Preserve exact drug names as provided
6. Keep sub-queries natural and grammatically correct

SPECIAL CASES:
- "interaction" between 2+ drugs → Keep as ONE sub-query with all drugs
- "food_interaction" → Keep food/substance in the sub-query
- Same intent for multiple drugs → Create SEPARATE sub-query per drug

Original Query: "{query}"
Drugs found: {json.dumps(drugs)}
Intents detected: {json.dumps(intents)}

IMPORTANT for "interaction" intent:
- The "drugs" array MUST include ALL drugs involved in the interaction
- Example: "Does paracetamol interact with aspirin?" → drugs: ["paracetamol", "aspirin"]

Output format (strict JSON array):
[
  {{
    "sub_query": "natural language question",
    "drug": "primary drug for filtering",
    "drugs": ["all", "drugs", "involved"],
    "intent": "one_intent"
  }}
]

Decompose now:
"""

        try:
            result = subprocess.run(
                ["ollama", "run", self.model_name],
                input=prompt,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="ignore",
                timeout=30
            )

            raw = result.stdout.strip()

            # Extract JSON array from response
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if not match:
                raise ValueError(f"No JSON array found: {raw[:500]}")

            data = json.loads(match.group())

            # Validate and clean the response
            validated = []
            for item in data:
                if not isinstance(item, dict):
                    continue

                sub_query = item.get("sub_query", "").strip()
                drug = item.get("drug", "").strip()
                item_drugs = item.get("drugs", [drug] if drug else [])
                intent = item.get("intent", "").strip()

                # Validate intent
                if intent not in ALLOWED_INTENTS:
                    continue

                # Ensure we have required fields
                if not sub_query or not intent:
                    continue

                # Ensure drug is set
                if not drug and item_drugs:
                    drug = item_drugs[0] if isinstance(item_drugs, list) else item_drugs

                # CRITICAL: For interaction intent, ensure ALL original drugs are included
                if intent == "interaction":
                    # Check which drugs from original query are mentioned in this sub-query
                    sq_lower = sub_query.lower()
                    mentioned_drugs = [d for d in drugs if d.lower() in sq_lower]
                    
                    # If sub-query mentions multiple drugs, use them all
                    if len(mentioned_drugs) >= 2:
                        item_drugs = mentioned_drugs
                    elif len(mentioned_drugs) == 1 and len(drugs) >= 2:
                        # Sub-query mentions only 1 drug but original has 2+ 
                        # Try to find the other drug(s) that should be included
                        item_drugs = drugs  # Include all original drugs

                validated.append({
                    "sub_query": sub_query,
                    "drug": drug.lower() if drug else "",
                    "drugs": [d.lower() for d in item_drugs] if isinstance(item_drugs, list) else [item_drugs.lower()],
                    "intent": intent
                })

            if validated:
                return validated

            # Fallback if LLM response was invalid
            raise ValueError("No valid sub-queries extracted")

        except Exception as e:
            print(f"[DEBUG] LLM decomposition failed: {e}")
            # Programmatic fallback: create sub-queries per drug per intent
            return self._programmatic_fallback(query, drugs, intents)

    def _programmatic_fallback(self, query: str, drugs: List[str], intents: List[str]) -> List[Dict[str, Any]]:
        """
        Fallback decomposition when LLM fails.
        Creates one sub-query per drug per intent (except interaction).
        """
        sub_queries = []

        for intent in intents:
            if intent == "interaction" and len(drugs) >= 2:
                # Interaction needs all drugs together
                sub_queries.append({
                    "sub_query": query,
                    "drug": drugs[0],
                    "drugs": drugs,
                    "intent": "interaction"
                })
            elif intent == "food_interaction":
                # Food interaction - use original query
                sub_queries.append({
                    "sub_query": query,
                    "drug": drugs[0] if drugs else "",
                    "drugs": drugs,
                    "intent": "food_interaction"
                })
            else:
                # Other intents: one sub-query per drug
                for drug in drugs:
                    sub_queries.append({
                        "sub_query": f"What is the {intent.replace('_', ' ')} of {drug}?",
                        "drug": drug,
                        "drugs": [drug],
                        "intent": intent
                    })

        return sub_queries if sub_queries else [{
            "sub_query": query,
            "drug": drugs[0] if drugs else "",
            "drugs": drugs,
            "intent": intents[0] if intents else "description"
        }]


# Quick test
if __name__ == "__main__":
    agent = QueryDecomposerAgent()

    # Test complex mixed-intent query
    test_query = "What are the uses of paracetamol and does it interact with aspirin?"
    test_drugs = ["paracetamol", "aspirin"]
    test_intents = ["indication", "interaction"]

    print("Query:", test_query)
    print("Drugs:", test_drugs)
    print("Intents:", test_intents)
    print("\nDecomposition:")

    result = agent.decompose(test_query, test_drugs, test_intents)
    for sq in result:
        print(f"  - {sq}")
