# retrieval/full_retrieval_pipeline.py

import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.index_loader import get_index
from retrieval.retriever import retrieve_from_index
from retrieval.query_decomposer import QueryDecomposer
from retrieval.intent_decision_agent import IntentDecisionAgent
from retrieval.interaction_shard_router import InteractionShardRouter
from retrieval.drug_extractor import extract_drug_names
from retrieval.interaction_filter import interaction_involves_all_drugs

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"
DEBUG = True

model = SentenceTransformer("intfloat/e5-base-v2")
decomposer = QueryDecomposer()
agent = IntentDecisionAgent()
_shard_router = None


def embed_query(query: str):
    emb = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def dominant_intent(sub_queries):
    intents = [agent.decide(q) for q in sub_queries]
    if "interaction" in intents:
        return "interaction"
    if "side_effect" in intents:
        return "side_effect"
    return "description"


def retrieve(query: str, top_k=10):
    global _shard_router

    sub_queries = decomposer.decompose(query)
    intent = dominant_intent(sub_queries)
    query_emb = embed_query(query)

    if DEBUG:
        print(f"[DEBUG] Sub-queries: {sub_queries}")
        print(f"[DEBUG] Dominant intent: {intent}")

    results = {}

    # ================= INTERACTION =================
    if intent == "interaction":
        interaction_shards = get_index(INDEX_ROOT, "interaction")

        if _shard_router is None:
            _shard_router = InteractionShardRouter(
                list(interaction_shards.keys())
            )

        drugs = extract_drug_names(query)

        if DEBUG:
            print(f"[DEBUG] Drugs extracted: {drugs}")

        if len(drugs) < 2:
            return {}

        # 🔑 ROUTE USING ALL DRUGS (CRITICAL FIX)
        shard_set = set()
        for drug in drugs:
            shard_set.update(_shard_router.route(drug))

        shard_names = sorted(shard_set)

        if DEBUG:
            print(f"[DEBUG] Searching shards: {shard_names}")

        candidates = []

        for shard in shard_names:
            index, meta = interaction_shards[shard]
            candidates.extend(
                retrieve_from_index(index, meta, query_emb, top_k)
            )

        filtered = [
            c for c in candidates
            if interaction_involves_all_drugs(
                c["doc"]["text"], drugs
            )
        ]

        if DEBUG:
            print(f"[DEBUG] ANN candidates: {len(candidates)}")
            print(f"[DEBUG] After filtering: {len(filtered)}")

        filtered.sort(key=lambda x: x["score"], reverse=True)

        if filtered:
            results["interaction"] = [
                f["doc"] for f in filtered[:top_k]
            ]
            return results

        # Safe fallback
        intent = "side_effect"

    # ================= SIDE EFFECT =================
    if intent == "side_effect":
        index, meta = get_index(INDEX_ROOT, "side_effect")
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        if hits:
            results["side_effect"] = [h["doc"] for h in hits]
            return results

    # ================= DESCRIPTION =================
    index, meta = get_index(INDEX_ROOT, "description")
    hits = retrieve_from_index(index, meta, query_emb, top_k)
    if hits:
        results["description"] = [h["doc"] for h in hits]

    return results