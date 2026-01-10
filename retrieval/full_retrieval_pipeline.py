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
intent_agent = IntentDecisionAgent()
_shard_router = None

INTENT_PRIORITY = ["interaction", "side_effect", "indication", "description"]


def embed_query(query: str):
    emb = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def extract_intents(sub_queries):
    intents = set()
    for q in sub_queries:
        intents.add(intent_agent.decide(q))

    # preserve priority order
    return [i for i in INTENT_PRIORITY if i in intents]


def retrieve(query: str, top_k=5):
    global _shard_router

    sub_queries = decomposer.decompose(query)
    intents = extract_intents(sub_queries)
    query_emb = embed_query(query)

    if DEBUG:
        print(f"[DEBUG] Sub-queries: {sub_queries}")
        print(f"[DEBUG] Intents detected: {intents}")

    results = {}

    # ================= INTERACTION =================
    if "interaction" in intents:
        interaction_shards = get_index(INDEX_ROOT, "interaction")

        if _shard_router is None:
            _shard_router = InteractionShardRouter(
                list(interaction_shards.keys())
            )

        drugs = extract_drug_names(query)

        if DEBUG:
            print(f"[DEBUG] Drugs extracted: {drugs}")

        if len(drugs) >= 2:
            shard_set = set()
            for drug in drugs:
                shard_set.update(_shard_router.route(drug))

            shard_names = sorted(shard_set)

            if DEBUG:
                print(f"[DEBUG] Searching interaction shards: {shard_names}")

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

            filtered.sort(key=lambda x: x["score"], reverse=True)

            if filtered:
                results["interaction"] = [
                    f["doc"] for f in filtered[:top_k]
                ]

    # ================= SIDE EFFECT =================
    if "side_effect" in intents:
        index, meta = get_index(INDEX_ROOT, "side_effect")
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        if hits:
            results["side_effect"] = [h["doc"] for h in hits]

    # ================= INDICATION =================
    if "indication" in intents:
        index, meta = get_index(INDEX_ROOT, "indication")
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        if hits:
            results["indication"] = [h["doc"] for h in hits]

    # ================= DESCRIPTION =================
    if "description" in intents:
        index, meta = get_index(INDEX_ROOT, "description")
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        if hits:
            results["description"] = [h["doc"] for h in hits]

    return results
