import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.query_handler_agent import QueryHandlerAgent
from retrieval.index_loader import get_index, load_interaction_shard
from retrieval.retriever import retrieve_from_index
from retrieval.interaction_shard_router import InteractionShardRouter
from retrieval.drug_extractor import extract_drug_names
from retrieval.interaction_filter import interaction_involves_all_drugs

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"
DEBUG = True

model = SentenceTransformer("intfloat/e5-base-v2")
query_agent = QueryHandlerAgent()
_shard_router = None

INTENT_ORDER = [
    "interaction",
    "food_interaction",
    "side_effect",
    "indication",
    "description"
]

def embed(query):
    v = model.encode(["query: " + query], convert_to_numpy=True).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)

def retrieve(query, top_k=5):
    global _shard_router

    analysis = query_agent.analyze(query)
    intents = [i for i in INTENT_ORDER if i in analysis["intents"]]
    query_emb = embed(query)

    if DEBUG:
        print("[DEBUG] Sub-queries:", analysis["sub_queries"])
        print("[DEBUG] Intents detected:", intents)

    results = {}

    if "interaction" in intents:
        shard_names = get_index(INDEX_ROOT, "interaction")
        if _shard_router is None:
            _shard_router = InteractionShardRouter(shard_names)

        drugs = extract_drug_names(query)
        if DEBUG:
            print("[DEBUG] Drugs extracted:", drugs)

        if len(drugs) >= 2:
            shard_set = set()
            for d in drugs:
                shard_set.update(_shard_router.route(d))

            candidates = []
            for s in shard_set:
                index, meta = load_interaction_shard(INDEX_ROOT, s)
                candidates.extend(
                    retrieve_from_index(index, meta, query_emb, top_k)
                )

            filtered = [
                c for c in candidates
                if interaction_involves_all_drugs(c["doc"]["text"], drugs)
            ]

            if filtered:
                filtered.sort(key=lambda x: x["score"], reverse=True)
                results["interaction"] = [f["doc"] for f in filtered[:top_k]]

    for intent in intents:
        if intent in results or intent == "interaction":
            continue

        index, meta = get_index(INDEX_ROOT, intent)
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        if hits:
            results[intent] = [h["doc"] for h in hits]

    return results