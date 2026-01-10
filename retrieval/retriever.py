# retriever.py

SIMILARITY_THRESHOLD = 0.6


def retrieve_from_index(index, metadata, query_emb, top_k=10):
    """
    Works with:
    - IndexFlat*
    - IndexHNSW*
    """

    scores, indices = index.search(query_emb, top_k)

    results = []
    seen_ids = set()

    for score, idx in zip(scores[0], indices[0]):
        if idx == -1 or score < SIMILARITY_THRESHOLD:
            continue

        doc = metadata[idx]

        if doc["id"] in seen_ids:
            continue

        seen_ids.add(doc["id"])

        results.append({
            "doc": doc,
            "score": float(score)
        })

    return results