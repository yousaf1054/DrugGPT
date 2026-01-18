import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.query_handler_agent import QueryHandlerAgent
from retrieval.index_loader import get_index, load_interaction_shard
from retrieval.retriever import retrieve_from_index
from retrieval.interaction_shard_router import InteractionShardRouter
from retrieval.interaction_filter import interaction_involves_all_drugs

# 🔴 NEW: LLM-based entity extractor
from retrieval.drug_extractor import DrugExtractorAgent

INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"
DEBUG = True

# =========================
# MODELS & AGENTS
# =========================
model = SentenceTransformer("intfloat/e5-base-v2")
query_agent = QueryHandlerAgent()
drug_extractor = DrugExtractorAgent()

_shard_router = None

INTENT_ORDER = [
    "interaction",
    "food_interaction",
    "side_effect",
    "indication",
    "description"
]

# =========================
# EMBEDDING FUNCTION
# =========================
def embed(query: str):
    """
    Convert query into normalized dense embedding.
    """
    vec = model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")

    return vec / np.linalg.norm(vec, axis=1, keepdims=True)

# =========================
# MAIN RETRIEVAL PIPELINE
# =========================
def retrieve(query: str, top_k: int = 5):
    """
    Final retrieval pipeline:
    - LLM intent detection
    - LLM entity extraction
    - Intent-aware dense retrieval
    """

    global _shard_router

    # ---------------------------------
    # 1. QUERY UNDERSTANDING (LLM)
    # ---------------------------------
    analysis = query_agent.analyze(query)
    intents = [i for i in INTENT_ORDER if i in analysis["intents"]]

    if not intents:
        intents = ["description"]  # safe fallback

    query_emb = embed(query)

    if DEBUG:
        print("[DEBUG] Sub-queries:", analysis["sub_queries"])
        print("[DEBUG] Intents detected:", intents)

    # ---------------------------------
    # 2. ENTITY EXTRACTION (LLM)
    # ---------------------------------
    entities = drug_extractor.extract(query)

    if DEBUG:
        print("[DEBUG] Extracted entities:", entities)

    results = {}

    # =================================
    # INTERACTION RETRIEVAL (SAFE PATH)
    # =================================
    if "interaction" in intents:
        shard_names = get_index(INDEX_ROOT, "interaction")

        if _shard_router is None:
            _shard_router = InteractionShardRouter(shard_names)

        # Interaction requires ≥ 2 drugs
        if len(entities) >= 2:
            shard_set = set()
            for drug in entities:
                shard_set.update(_shard_router.route(drug))

            candidates = []
            for shard in shard_set:
                index, meta = load_interaction_shard(INDEX_ROOT, shard)
                candidates.extend(
                    retrieve_from_index(index, meta, query_emb, top_k)
                )

            # HARD SAFETY FILTER
            filtered = [
                c for c in candidates
                if interaction_involves_all_drugs(
                    c["doc"]["text"],
                    entities
                )
            ]

            if filtered:
                filtered.sort(key=lambda x: x["score"], reverse=True)
                results["interaction"] = [
                    f["doc"] for f in filtered[:top_k]
                ]

    # =================================
    # NON-INTERACTION RETRIEVAL
    # (DENSE ONLY, NO HYBRID)
    # =================================
    for intent in intents:
        if intent == "interaction":
            continue

        index, meta = get_index(INDEX_ROOT, intent)
        hits = retrieve_from_index(index, meta, query_emb, top_k)

        if hits:
            results[intent] = [h["doc"] for h in hits]

    return results