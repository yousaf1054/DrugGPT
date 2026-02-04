import numpy as np
from sentence_transformers import SentenceTransformer

from retrieval.query_handler_agent import QueryHandlerAgent
from retrieval.query_rewriter_agent import QueryRewriterAgent
from retrieval.query_decomposer_agent import QueryDecomposerAgent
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
query_decomposer = QueryDecomposerAgent()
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
def _retrieve_for_subquery(sub_query_obj: dict, top_k: int) -> dict:
    """
    Retrieve documents for a single atomic sub-query.
    
    Args:
        sub_query_obj: Dict with keys: sub_query, drug, drugs, intent
        top_k: Number of results to return
        
    Returns:
        Dict with sub_query info and retrieved docs
    """
    global _shard_router
    
    sub_query = sub_query_obj["sub_query"]
    target_drug = sub_query_obj["drug"].lower()
    all_drugs = [d.lower() for d in sub_query_obj["drugs"]]
    intent = sub_query_obj["intent"]
    
    print(f"[DEBUG] Retrieving for sub-query: '{sub_query}' | drug={target_drug} | drugs={all_drugs} | intent={intent}")
    
    # Embed the sub-query
    query_emb = embed(sub_query)
    
    docs = []
    
    # --------------------------------------------------
    # INTERACTION RETRIEVAL (sharded index - special handling)
    # --------------------------------------------------
    if intent == "interaction":
        shard_names = get_index(INDEX_ROOT, "interaction")
        
        if _shard_router is None:
            _shard_router = InteractionShardRouter(shard_names)
        
        # Route to relevant shards based on all drugs
        shard_set = set()
        for d in all_drugs:
            shard_set.update(_shard_router.route(d))
        
        candidates = []
        for shard in shard_set:
            index, meta = load_interaction_shard(INDEX_ROOT, shard)
            candidates.extend(
                retrieve_from_index(index, meta, query_emb, top_k)
            )
        
        # Filter: interaction must involve ALL drugs
        if len(all_drugs) >= 2:
            filtered = [
                c for c in candidates
                if interaction_involves_all_drugs(c["doc"]["text"], all_drugs)
            ]
        else:
            # Single drug interaction query - just filter by that drug
            filtered = [
                c for c in candidates
                if target_drug in c["doc"].get("text", "").lower()
            ]
        
        if filtered:
            filtered.sort(key=lambda x: x["score"], reverse=True)
            docs = [f["doc"] for f in filtered[:top_k]]
        elif candidates:
            # Fallback to semantic results
            candidates.sort(key=lambda x: x["score"], reverse=True)
            docs = [c["doc"] for c in candidates[:top_k]]
    
    # --------------------------------------------------
    # FOOD INTERACTION RETRIEVAL
    # --------------------------------------------------
    elif intent == "food_interaction":
        index, meta = get_index(INDEX_ROOT, intent)
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        
        # Filter by drug if specified
        if target_drug:
            filtered = []
            for h in hits:
                doc = h["doc"]
                doc_drug = doc.get("drug", "").lower()
                doc_text = doc.get("text", "").lower()
                
                if target_drug in doc_drug or target_drug in doc_text:
                    filtered.append(doc)
            
            docs = filtered if filtered else [h["doc"] for h in hits]
        else:
            docs = [h["doc"] for h in hits]
    
    # --------------------------------------------------
    # OTHER INTENTS (description, indication, side_effect)
    # --------------------------------------------------
    else:
        index, meta = get_index(INDEX_ROOT, intent)
        hits = retrieve_from_index(index, meta, query_emb, top_k)
        
        filtered_docs = []
        for h in hits:
            doc = h["doc"]
            doc_drug = doc.get("drug", "").lower()
            doc_text = doc.get("text", "").lower()
            
            # Filter by target drug
            if target_drug in doc_drug or target_drug in doc_text:
                filtered_docs.append(doc)
        
        # Fallback to semantic results if no match
        if not filtered_docs and hits:
            print(f"[DEBUG] No drug-matched docs, using semantic results")
            filtered_docs = [h["doc"] for h in hits]
        
        docs = filtered_docs
    
    return {
        "sub_query": sub_query,
        "drug": target_drug,
        "intent": intent,
        "docs": docs
    }


# --------------------------------------------------
def retrieve(query: str, image_path: str | None = None, top_k: int = 5):
    """
    Main retrieval pipeline with QUERY DECOMPOSITION support.

    NEW FLOW:
        1. Drug Extraction (+ OCR if image provided)
        2. Intent Detection
        3. Query Decomposition (splits multi-drug/multi-intent queries)
        4. Parallel Retrieval (one retrieval per sub-query)
        5. Result Aggregation (grouped by sub-query)
    
    Returns:
        Dict with structure:
        {
            "sub_queries": [
                {
                    "sub_query": "What are the side effects of aspirin?",
                    "drug": "aspirin",
                    "intent": "side_effect",
                    "docs": [...]
                },
                ...
            ],
            # Legacy format for backward compatibility
            "intent_name": [docs]  
        }
    """
    print("[DEBUG] retrieve() called with image_path =", image_path)

    # ==========================================================
    # STEP 1: DRUG EXTRACTION
    # ==========================================================
    has_image = image_path is not None and len(str(image_path).strip()) > 0

    if has_image:
        print("[DEBUG] FLOW: Text + Image mode")
        
        # OCR image analysis
        image_entities = image_agent.analyze(image_path)
        print("[DEBUG] OCR extracted entities:", image_entities)
        
        # Drug extraction with OCR hints
        drugs = drug_extractor.extract(query, image_entities=image_entities)
    else:
        print("[DEBUG] FLOW: Text-only mode")
        drugs = drug_extractor.extract(query, image_entities=None)
    
    # Filter generic terms
    drugs = [d.lower() for d in drugs if d.lower() not in GENERIC_ENTITIES]
    print("[DEBUG] Extracted drugs:", drugs)

    if not drugs:
        print("[DEBUG] No valid drug found. Retrieval aborted.")
        return {"sub_queries": [], "error": "No drugs found in query"}

    # ==========================================================
    # STEP 2: QUERY REWRITING (image case only)
    # ==========================================================
    if has_image and drugs[0].lower() not in query.lower():
        final_query = query_rewriter.rewrite(query, drugs[0])
        print("[DEBUG] Rewritten query:", final_query)
    else:
        final_query = query

    # ==========================================================
    # STEP 3: INTENT DETECTION
    # ==========================================================
    analysis = query_agent.analyze(final_query)
    intents = [i for i in INTENT_ORDER if i in analysis.get("intents", [])]
    print("[DEBUG] Intents detected:", intents)

    if not intents:
        intents = ["description"]  # Default fallback
        print("[DEBUG] No intents detected, defaulting to 'description'")

    # ==========================================================
    # STEP 4: QUERY DECOMPOSITION
    # ==========================================================
    sub_queries = query_decomposer.decompose(final_query, drugs, intents)
    print(f"[DEBUG] Decomposed into {len(sub_queries)} sub-queries:")
    for sq in sub_queries:
        print(f"  - {sq['sub_query']} [drug={sq['drug']}, intent={sq['intent']}]")

    # ==========================================================
    # STEP 5: PARALLEL RETRIEVAL (per sub-query)
    # ==========================================================
    results = {"sub_queries": []}
    
    for sq_obj in sub_queries:
        sq_result = _retrieve_for_subquery(sq_obj, top_k)
        results["sub_queries"].append(sq_result)
        
        # Also populate legacy format for backward compatibility
        intent = sq_result["intent"]
        if intent not in results:
            results[intent] = []
        results[intent].extend(sq_result["docs"])

    # Deduplicate legacy results
    for intent in list(results.keys()):
        if intent != "sub_queries" and isinstance(results[intent], list):
            seen = set()
            unique_docs = []
            for doc in results[intent]:
                doc_id = doc.get("text", "")[:100]  # Use first 100 chars as ID
                if doc_id not in seen:
                    seen.add(doc_id)
                    unique_docs.append(doc)
            results[intent] = unique_docs[:top_k]

    print(f"[DEBUG] Total sub-query results: {len(results['sub_queries'])}")
    return results