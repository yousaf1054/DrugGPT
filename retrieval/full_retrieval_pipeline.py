import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.query_handler_agent import QueryHandlerAgent
from retrieval.query_rewriter_agent import QueryRewriterAgent
from retrieval.index_loader import get_index, load_interaction_shard
from retrieval.retriever import retrieve_from_index
from retrieval.interaction_shard_router import InteractionShardRouter
from retrieval.interaction_filter import interaction_involves_all_drugs

from retrieval.drug_extractor_agent import DrugExtractorAgent
from retrieval.drug_image_analyzer_ocr import DrugImageAnalyzerAgent


# --------------------------------------------------
# CONFIG
# --------------------------------------------------
INDEX_ROOT = r"C:\Users\91984\Documents\phase_two\indexes"
DEBUG = True

# --------------------------------------------------
# MODELS & AGENTS
# --------------------------------------------------
embedding_model = SentenceTransformer(
    r"C:\Users\91984\.cache\huggingface\hub\models--intfloat--e5-base-v2\snapshots\f52bf8ec8c7124536f0efb74aca902b2995e5bcd"
)


query_agent = QueryHandlerAgent()
query_rewriter = QueryRewriterAgent()
drug_extractor = DrugExtractorAgent()

image_agent = DrugImageAnalyzerAgent(
    tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

_shard_router = None

INTENT_ORDER = [
    "interaction",
    "food_interaction",
    "side_effect",
    "indication",
    "description"
]

GENERIC_ENTITIES = {
    "drug", "medicine", "tablet", "tablets",
    "pill", "capsule", "capsules", "syrup"
}


# --------------------------------------------------
def embed(query: str):
    vec = embedding_model.encode(
        ["query: " + query],
        convert_to_numpy=True
    ).astype("float32")
    return vec / np.linalg.norm(vec, axis=1, keepdims=True)


# --------------------------------------------------
def retrieve(query: str, image_path: str | None = None, top_k: int = 5):
    """
    Main retrieval pipeline with TWO conditional flows:

    FLOW 1: TEXT + IMAGE INPUT
        OCR → Drug Extraction → Query Rewriting → Intent Detection → Embedding → Retrieval

    FLOW 2: TEXT-ONLY INPUT
        Drug Extraction → Intent Detection → Embedding → Retrieval
    """
    global _shard_router

    print("[DEBUG] retrieve() called with image_path =", image_path)

    # ==========================================================
    # FLOW BRANCHING: Determine input modality
    # ==========================================================
    has_image = image_path is not None and len(str(image_path).strip()) > 0

    if has_image:
        # --------------------------------------------------
        # FLOW 1: TEXT + IMAGE INPUT
        # --------------------------------------------------
        print("[DEBUG] FLOW 1: Text + Image mode")

        # Step 1.1: OCR IMAGE ANALYSIS
        # Extract candidate drug names from the uploaded image
        image_entities = image_agent.analyze(image_path)
        print("[DEBUG] OCR extracted entities:", image_entities)

        # Step 1.2: DRUG EXTRACTION (Image-aware mode)
        # Validates OCR candidates and extracts additional entities from query
        drugs = drug_extractor.extract(query, image_entities=image_entities)
        drugs = [d for d in drugs if d not in GENERIC_ENTITIES]
        print("[DEBUG] Final extracted entities:", drugs)

        if not drugs:
            print("[DEBUG] No valid drug found. Retrieval aborted.")
            return {}

        primary_drug = drugs[0]

        # Step 1.3: QUERY REWRITING (Image case only)
        # Inject extracted drug name into the query if not already present
        if primary_drug.lower() not in query.lower():
            final_query = query_rewriter.rewrite(query, primary_drug)
            print("[DEBUG] Rewritten query:", final_query)
        else:
            final_query = query
            print("[DEBUG] Drug already in query, no rewrite needed")

        # Step 1.4: INTENT DETECTION (on rewritten query)
        # Analyze the grounded query for user intents
        analysis = query_agent.analyze(final_query)
        intents = [i for i in INTENT_ORDER if i in analysis.get("intents", [])]
        print("[DEBUG] Intents detected:", intents)

        # Step 1.5: EMBEDDING (rewritten query)
        query_emb = embed(final_query)

    else:
        # --------------------------------------------------
        # FLOW 2: TEXT-ONLY INPUT
        # --------------------------------------------------
        print("[DEBUG] FLOW 2: Text-only mode")

        # Step 2.1: DRUG EXTRACTION (Text-only mode)
        # Extract entities directly from the text query (no OCR)
        drugs = drug_extractor.extract(query, image_entities=None)
        drugs = [d for d in drugs if d not in GENERIC_ENTITIES]
        print("[DEBUG] Extracted entities from text:", drugs)

        if not drugs:
            print("[DEBUG] No valid drug found. Retrieval aborted.")
            return {}

        primary_drug = drugs[0]

        # Step 2.2: NO QUERY REWRITING (text-only mode)
        # Use original query as-is
        final_query = query
        print("[DEBUG] Using original query (no rewrite)")

        # Step 2.3: INTENT DETECTION (on original query)
        analysis = query_agent.analyze(final_query)
        intents = [i for i in INTENT_ORDER if i in analysis.get("intents", [])]
        print("[DEBUG] Intents detected:", intents)

        # Step 2.4: EMBEDDING (original query)
        query_emb = embed(final_query)

    # ==========================================================
    # COMMON RETRIEVAL LOGIC (both flows converge here)
    # ==========================================================
    results = {}

    # --------------------------------------------------
    # INTERACTION RETRIEVAL (requires 2+ drugs)
    # --------------------------------------------------
    if "interaction" in intents and len(drugs) >= 2:
        shard_names = get_index(INDEX_ROOT, "interaction")

        if _shard_router is None:
            _shard_router = InteractionShardRouter(shard_names)

        shard_set = set()
        for d in drugs:
            shard_set.update(_shard_router.route(d))

        candidates = []
        for shard in shard_set:
            index, meta = load_interaction_shard(INDEX_ROOT, shard)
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

    # --------------------------------------------------
    # OTHER INTENTS RETRIEVAL
    # --------------------------------------------------
    for intent in intents:
        if intent == "interaction" or intent in results:
            continue

        index, meta = get_index(INDEX_ROOT, intent)
        hits = retrieve_from_index(index, meta, query_emb, top_k)

        filtered_docs = []

        for h in hits:
            doc = h["doc"]
            doc_drug = doc.get("drug", "").lower()
            doc_text = doc.get("text", "").lower()

            # Primary: metadata match
            if primary_drug in doc_drug:
                filtered_docs.append(doc)
                continue

            # Fallback: text match
            if primary_drug in doc_text:
                filtered_docs.append(doc)

        # Final fallback: return semantic hits if nothing matched
        if not filtered_docs and hits:
            print("[DEBUG] Falling back to semantic-only results")
            filtered_docs = [h["doc"] for h in hits]

        if filtered_docs:
            results[intent] = filtered_docs

    return results