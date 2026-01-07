def route_intents(query: str):
    """
    Rule-based intent detection.
    Returns a list of detected intents.
    """
    q = query.lower()
    intents = []

    # DESCRIPTION
    if any(k in q for k in [
        "what is",
        "describe",
        "mechanism",
        "how does",
        "explain"
    ]):
        intents.append("description")

    # INDICATION
    if any(k in q for k in [
        "use",
        "used for",
        "treat",
        "indication",
        "prescribed for"
    ]):
        intents.append("indication")

    # SIDE EFFECTS
    if any(k in q for k in [
        "side effect",
        "adverse",
        "risk",
        "harm",
        "reaction"
    ]):
        intents.append("side_effect")

    # FOOD INTERACTIONS
    if any(k in q for k in [
        "food",
        "diet",
        "eat",
        "avoid eating",
        "meal"
    ]):
        intents.append("food_interaction")

    # DRUG INTERACTIONS
    if any(k in q for k in [
        "interact",
        "interaction",
        "combine with",
        "together with"
    ]):
        intents.append("interaction")

    # Fallback
    if not intents:
        intents.append("description")

    return list(set(intents))