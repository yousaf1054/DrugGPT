from retrieval.index_loader import load_knowledge_base
from retrieval.intent_router import route_intents
from retrieval.retriever import retrieve_from_index
from retrieval.interaction_retriever import retrieve_from_interaction_indices

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"

KB = load_knowledge_base(INDEX_ROOT)


def retrieve(query, top_k=5):
    intents = route_intents(query)
    final_results = {}

    for intent in intents:
        if intent == "interaction":
            hits = retrieve_from_interaction_indices(
                KB["interaction"], query, top_k
            )
            final_results[intent] = [h["doc"] for h in hits]
        else:
            index, meta = KB[intent]
            hits = retrieve_from_index(index, meta, query, top_k)
            final_results[intent] = [h["doc"] for h in hits]

    return final_results
