from retrieval.intent_router import route_intents

queries = [
    "What is cetuximab?",
    "What is doxycycline used for?",
    "Side effects of warfarin",
    "What food should I avoid while taking warfarin?",
    "Can lepirudin interact with apixaban?",
    "Explain warfarin and its side effects"
]

for q in queries:
    print(q, "→", route_intents(q))
