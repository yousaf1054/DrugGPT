# full_retrieval_pipeline.py

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.index_loader import get_index
from retrieval.retriever import retrieve_from_index
from retrieval.query_decomposer import QueryDecomposer
from retrieval.intent_decision_agent import IntentDecisionAgent
from retrieval.interaction_shard_router import InteractionShardRouter
from retrieval.drug_extractor import extract_drug_names

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"

model = SentenceTransformer("intfloat/e5-base-v2")

decomposer = QueryDecomposer()
agent = IntentDecisionAgent()

# Will be initialized lazily
_shard_router = None


def _embed_query(query: str):
    emb = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def retrieve(query: str, top_k=5):
    global _shard_router

    sub_queries = decomposer.decompose(query)
    query_emb = _embed_query(query)

    results = {}

    for sub_q in sub_queries:
        intent = agent.decide(sub_q)

        # ---------- NON-INTERACTION ----------
        if intent != "interaction":
            index, meta = get_index(INDEX_ROOT, intent)
            hits = retrieve_from_index(index, meta, query_emb, top_k)
            if hits:
                results[intent] = [h["doc"] for h in hits]
            continue

        # ---------- INTERACTION (SHARD ROUTED) ----------
        interaction_shards = get_index(INDEX_ROOT, "interaction")

        if _shard_router is None:
            _shard_router = InteractionShardRouter(
                list(interaction_shards.keys())
            )

        drugs = extract_drug_names(sub_q)
        drug = drugs[0] if drugs else None

        shard_names = _shard_router.route(drug)

        interaction_hits = []
        for shard in shard_names:
            index, meta = interaction_shards[shard]
            interaction_hits.extend(
                retrieve_from_index(index, meta, query_emb, top_k)
            )

        interaction_hits.sort(key=lambda x: x["score"], reverse=True)
        if interaction_hits:
            results["interaction"] = [
                h["doc"] for h in interaction_hits[:top_k]
            ]

    return results