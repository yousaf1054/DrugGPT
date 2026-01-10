from retrieval.retriever import retrieve_from_index


def retrieve_from_interaction_indices(interaction_indices, query, top_k=5):
    all_hits = []

    for index, meta in interaction_indices:
        all_hits.extend(
            retrieve_from_index(index, meta, query, top_k)
        )

    seen_pairs = set()
    unique_hits = []

    for item in all_hits:
        doc = item["doc"]
        text = doc["text"]
        drug = doc["metadata"]["drug"]

        if " interacts with " not in text:
            continue

        interacting = text.split(" interacts with ")[1].split(".")[0].strip()
        pair_key = (drug.lower(), interacting.lower())

        if pair_key in seen_pairs:
            continue

        seen_pairs.add(pair_key)
        unique_hits.append(item)

    unique_hits.sort(key=lambda x: x["score"], reverse=True)
    return unique_hits[:top_k]
