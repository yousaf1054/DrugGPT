import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/e5-base-v2"
SIMILARITY_THRESHOLD = 0.6

model = SentenceTransformer(MODEL_NAME)


def l2_normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def retrieve_from_index(index, metadata, query, top_k=5):
    query_emb = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")

    query_emb = l2_normalize(query_emb)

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
        results.append({"doc": doc, "score": float(score)})

    return results