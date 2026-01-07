import faiss
import json
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "intfloat/e5-base-v2"

model = SentenceTransformer(MODEL_NAME)


def l2_normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def retrieve_from_index(index, metadata, query, top_k=5):
    """
    Search a single FAISS index.
    """
    query_emb = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")

    query_emb = l2_normalize(query_emb)

    scores, indices = index.search(query_emb, top_k)

    results = []
    for idx in indices[0]:
        if idx == -1:
            continue
        results.append(metadata[idx])

    return results