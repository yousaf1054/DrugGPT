def route_intents(query: str):
    q = query.lower()
    intents = []

    if any(k in q for k in ["what is", "describe", "mechanism", "explain"]):
        intents.append("description")

    if any(k in q for k in ["use", "used for", "treat", "indication"]):
        intents.append("indication")

    if any(k in q for k in ["side effect", "adverse", "risk", "reaction"]):
        intents.append("side_effect")

    if any(k in q for k in ["food", "diet", "eat", "meal"]):
        intents.append("food_interaction")

    if any(k in q for k in ["interact", "interaction", "combine with"]):
        intents.append("interaction")

    if not intents:
        intents.append("description")

    return list(set(intents))