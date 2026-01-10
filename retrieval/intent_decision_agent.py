# intent_decision_agent.py

class IntentDecisionAgent:
    """
    Decides ONE intent per sub-query.
    No LLM. Deterministic.
    """

    INTENT_SIGNALS = {
        "description": ["what is", "what drug", "define", "explain"],
        "indication": ["use", "uses", "used for", "treat"],
        "side_effect": ["side effect", "side effects", "adverse", "risk"],
        "interaction": ["interact", "interaction", "combine", "with"],
        "food_interaction": ["food", "diet", "eat","drink"]
    }

    def decide(self, sub_query: str) -> str:
        q = sub_query.lower()
        scores = {k: 0 for k in self.INTENT_SIGNALS}

        for intent, keywords in self.INTENT_SIGNALS.items():
            for kw in keywords:
                if kw in q:
                    scores[intent] += 1

        # Priority rules (dependency-aware)
        if scores["description"] > 0:
            return "description"
        if scores["interaction"] > 0:
            return "interaction"
        if scores["side_effect"] > 0:
            return "side_effect"

        return max(scores, key=scores.get)
