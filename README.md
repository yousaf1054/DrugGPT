# DrugGPT - Medical Drug Question-Answering System

A Retrieval-Augmented Generation (RAG) system for answering medical drug-related questions. The system supports both text queries and image-based queries (drug packaging photos).

---

## 📁 Project Structure

```
phase_two/
├── UI/                           # Streamlit User Interface
│   ├── app.py                    # Main Streamlit application
│   ├── ui_config.py              # UI configuration settings
│   ├── ui_helpers.py             # UI utility functions
│   └── styles.css                # Custom CSS styles
│
├── retrieval/                    # Core Retrieval Pipeline
│   ├── full_retrieval_pipeline.py    # Main orchestrator
│   ├── drug_extractor_agent.py       # LLM-based entity extraction
│   ├── drug_image_analyzer_ocr.py    # OCR for drug images
│   ├── query_handler_agent.py        # Intent detection
│   ├── query_decomposer_agent.py     # Query decomposition (NEW)
│   ├── query_rewriter_agent.py       # Query rewriting (image mode)
│   ├── index_loader.py               # FAISS index loading
│   ├── retriever.py                  # Vector similarity search
│   ├── interaction_shard_router.py   # Interaction index routing
│   └── interaction_filter.py         # Drug interaction validation
│
├── indexes/                      # FAISS Vector Indexes
│   ├── description/              # Drug description index
│   ├── indication/               # Drug indication index
│   ├── side_effect/              # Side effect index
│   ├── food_interaction/         # Food interaction index
│   └── interaction_part_*/       # Sharded drug-drug interaction indexes
│
├── data/                         # Data Storage
│   ├── raw/                      # Raw source data files
│   ├── cleaned/                  # Cleaned/deduplicated data
│   ├── final/                    # Final knowledge base
│   └── intermediate/             # Processing intermediates
│
├── ingest/                       # Data Ingestion Pipeline
│   ├── adapters/                 # Data source adapters
│   ├── merge.py                  # Data merging logic
│   ├── schema.py                 # Data schema definitions
│   └── utils.py                  # Utility functions
│
├── embed/                        # Embedding Generation
│   ├── build_faiss_e5.py         # FAISS index builder
│   ├── split_by_type.py          # Split by knowledge type
│   └── split_interactions.py     # Shard interaction data
│
├── models/                       # Model Utilities
│   └── embedding.py              # Embedding model loader
│
└── uploads/                      # Uploaded drug images
```

---

## 🔄 System Architecture & Data Flow

### High-Level Flow Diagram

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              USER INPUT                                      │
│                    (Text Query + Optional Drug Image)                        │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                           UI/app.py (Streamlit)                              │
│  • Accepts user query via chat input                                         │
│  • Accepts optional drug image upload                                        │
│  • Saves image to uploads/ directory                                         │
│  • Display mode: "By Sub-Query" or "By Intent"                               │
│  • Calls retrieve() function                                                 │
│  • Displays results grouped by sub-query or intent                           │
└─────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│                  full_retrieval_pipeline.py                                  │
│                      (Main Orchestrator)                                     │
│                                                                              │
│  INPUT:  query: str, image_path: str | None, top_k: int                      │
│  OUTPUT: {                                                                   │
│            "sub_queries": [{sub_query, drug, intent, docs}, ...],            │
│            "intent_name": [docs]  (legacy format)                            │
│          }                                                                   │
│                                                                              │
│  NEW FLOW (with Query Decomposition):                                        │
│  1. Drug Extraction (+ OCR if image provided)                                │
│  2. Intent Detection                                                         │
│  3. Query Decomposition (splits multi-drug/multi-intent queries)             │
│  4. Per-SubQuery Retrieval (proper drug filtering per sub-query)             │
│  5. Result Aggregation (grouped by sub-query)                                │
└─────────────────────────────────────────────────────────────────────────────┘
```

---

## 🔀 Two Processing Flows

### FLOW 1: Text + Image Input

When user uploads a drug image along with their query:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          FLOW 1: TEXT + IMAGE                                 │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │        Step 1.1: OCR              │
                    │   drug_image_analyzer_ocr.py      │
                    │                                   │
                    │   INPUT:  image_path              │
                    │   OUTPUT: ["aspirin", "nsaid",    │
                    │            "bufferio", ...]       │
                    │                                   │
                    │   • Reads image with OpenCV       │
                    │   • Applies grayscale + threshold │
                    │   • Extracts text via Tesseract   │
                    │   • Filters drug-like tokens      │
                    │   • Ranks: active > brand > mfg   │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 1.2: Drug Extraction         │
                    │       drug_extractor_agent.py       │
                    │                                     │
                    │   INPUT:  query, ocr_candidates     │
                    │   OUTPUT: ["aspirin"]               │
                    │                                     │
                    │   • Uses IMAGE_AWARE_PROMPT         │
                    │   • LLM validates OCR candidates    │
                    │   • Filters garbage (meme, robert)  │
                    │   • Returns validated drug names    │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 1.3: Query Rewriting         │
                    │       query_rewriter_agent.py       │
                    │                                     │
                    │   INPUT:  "what are the uses?",     │
                    │           "aspirin"                 │
                    │   OUTPUT: "What are the uses of     │
                    │            Aspirin?"                │
                    │                                     │
                    │   • Injects drug name into query    │
                    │   • Only if drug not in query       │
                    │   • Preserves original intent       │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 1.4: Intent Detection        │
                    │       query_handler_agent.py        │
                    │                                     │
                    │   INPUT:  rewritten_query           │
                    │   OUTPUT: ["indication"]            │
                    │                                     │
                    │   • Analyzes query for intents      │
                    │   • Maps to: description,           │
                    │     indication, side_effect,        │
                    │     interaction, food_interaction   │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 1.5: Embedding               │
                    │       embed() function              │
                    │                                     │
                    │   INPUT:  final_query               │
                    │   OUTPUT: float32 vector [768]      │
                    │                                     │
                    │   • Uses e5-base-v2 model           │
                    │   • Adds "query: " prefix           │
                    │   • L2 normalizes vector            │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                              [COMMON RETRIEVAL]
```

---

### FLOW 2: Text-Only Input

When user provides only a text query (no image):

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          FLOW 2: TEXT-ONLY                                    │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │   Step 2.1: Drug Extraction       │
                    │       drug_extractor_agent.py     │
                    │                                   │
                    │   INPUT:  query, None             │
                    │   OUTPUT: ["aspirin"]             │
                    │                                   │
                    │   • Uses TEXT_ONLY_PROMPT         │
                    │   • Extracts drugs from text      │
                    │   • No OCR candidates to validate │
                    └─────────────────┬─────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 2.2: NO Query Rewriting      │
                    │                                     │
                    │   • Query already has drug name     │
                    │   • Skip rewriting step             │
                    │   • Use original query as-is        │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 2.3: Intent Detection        │
                    │       query_handler_agent.py        │
                    │                                     │
                    │   (Same as Flow 1, Step 1.4)        │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 2.4: Embedding               │
                    │       embed() function              │
                    │                                     │
                    │   (Same as Flow 1, Step 1.5)        │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                              [COMMON RETRIEVAL]
```

---

## 🔍 Common Retrieval Logic (Both Flows)

After either flow completes, retrieval proceeds:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                         COMMON RETRIEVAL LOGIC                                │
└──────────────────────────────────────────────────────────────────────────────┘
                                      │
                                      ▼
            ┌─────────────────────────────────────────────────┐
            │         Intent-Based Index Selection            │
            │                                                 │
            │   intents = ["side_effect", "indication"]       │
            │                                                 │
            │   For each intent:                              │
            │   • Get corresponding FAISS index               │
            │   • Perform similarity search                   │
            │   • Filter results by drug name                 │
            └─────────────────────────┬───────────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                   │
                    ▼                                   ▼
    ┌───────────────────────────┐     ┌────────────────────────────────┐
    │  INTERACTION RETRIEVAL    │     │   OTHER INTENTS RETRIEVAL      │
    │  (if 2+ drugs detected)   │     │   (side_effect, indication,    │
    │                           │     │    description, food_int)      │
    │  • Route to relevant      │     │                                │
    │    shards via hash        │     │  ┌────────────────────────┐    │
    │  • Search each shard      │     │  │   index_loader.py      │    │
    │  • Filter: both drugs     │     │  │   get_index()          │    │
    │    must be in doc text    │     │  │                        │    │
    │                           │     │  │   INPUT: root, intent  │    │
    │  ┌─────────────────────┐  │     │  │   OUTPUT: (index,meta) │    │
    │  │ interaction_shard_  │  │     │  └────────────┬───────────┘    │
    │  │ router.py           │  │     │               │                │
    │  │                     │  │     │               ▼                │
    │  │ INPUT: drug_name    │  │     │  ┌────────────────────────┐    │
    │  │ OUTPUT: [shard_001, │  │     │  │   retriever.py         │    │
    │  │         shard_003]  │  │     │  │   retrieve_from_index()│    │
    │  └─────────────────────┘  │     │  │                        │    │
    │                           │     │  │   INPUT: index, meta,  │    │
    │  ┌─────────────────────┐  │     │  │          query_emb,    │    │
    │  │ interaction_filter  │  │     │  │          top_k         │    │
    │  │ .py                 │  │     │  │   OUTPUT: [{doc,score}]│    │
    │  │                     │  │     │  └────────────┬───────────┘    │
    │  │ Validates both      │  │     │               │                │
    │  │ drugs appear in     │  │     │               ▼                │
    │  │ the document text   │  │     │  ┌────────────────────────┐    │
    │  └─────────────────────┘  │     │  │   Post-Filter          │    │
    │                           │     │  │                        │    │
    └───────────────┬───────────┘     │  │   • Match drug name    │    │
                    │                 │  │     in doc.drug field  │    │
                    │                 │  │   • OR in doc.text     │    │
                    │                 │  │   • Fallback: return   │    │
                    │                 │  │     semantic hits      │    │
                    │                 │  └────────────┬───────────┘    │
                    │                 │               │                │
                    │                 └───────────────┼────────────────┘
                    │                                 │
                    └─────────────────┬───────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │           FINAL OUTPUT              │
                    │                                     │
                    │   {                                 │
                    │     "side_effect": [doc1, doc2...], │
                    │     "indication": [doc3, doc4...]   │
                    │   }                                 │
                    │                                     │
                    │   Each doc contains:                │
                    │   • id: unique identifier           │
                    │   • text: document content          │
                    │   • metadata: {drug, source, type}  │
                    └─────────────────────────────────────┘
```

---

## 📄 Component Details

### 1. `UI/app.py` - Streamlit Interface

**Purpose:** User-facing chat interface for drug queries

**Input:**
- User text query (chat input)
- Optional drug image upload (sidebar)
- Top-K slider (1-10)

**Output:**
- Chat history with query/response pairs
- Results grouped by intent (side_effect, indication, etc.)

**Flow:**
```python
query = st.chat_input(...)           # Get user query
image_path = save_uploaded_image()   # Save to uploads/
results = retrieve(query, image_path, top_k)  # Call pipeline
display_results(results)             # Show in chat
```

---

### 2. `retrieval/drug_image_analyzer_ocr.py` - OCR Agent

**Purpose:** Extract text from drug packaging images using Tesseract OCR

**Input:**
- `image_path: str` - Path to uploaded drug image

**Output:**
- `list[str]` - Ranked list of candidate drug names
  - Example: `["aspirin", "nsaid", "bufferio", "robert"]`

**Processing Steps:**
1. Load image with OpenCV
2. Convert to grayscale
3. Apply Otsu thresholding
4. Extract text via Tesseract
5. Tokenize and filter (remove "tablet", "mg", etc.)
6. Rank by drug-likelihood (active ingredients first)

**Ranking Logic:**
- **Primary:** Words ending in `-ol`, `-ine`, `-ide` (active ingredients)
- **Secondary:** Brand names
- **Tertiary:** Manufacturer names

---

### 3. `retrieval/drug_extractor_agent.py` - Entity Extractor

**Purpose:** LLM-based extraction and validation of drug/food/substance names

**Input:**
- `query: str` - User's query text
- `image_entities: list[str] | None` - OCR candidates (if image mode)

**Output:**
- `list[str]` - Validated entity names (lowercase, deduplicated)
  - Example: `["aspirin"]`

**Two Modes:**

| Mode | Prompt Used | Behavior |
|------|-------------|----------|
| TEXT-ONLY | `TEXT_ONLY_EXTRACTION_PROMPT` | Extract drugs from query text only |
| TEXT+IMAGE | `IMAGE_AWARE_EXTRACTION_PROMPT` | Validate OCR candidates + extract from query |

**Key Behavior:**
- In IMAGE mode, LLM validates OCR candidates (filters garbage like "meme", "robert")
- Only returns LLM-validated entities (does NOT inject raw OCR)
- Removes invalid placeholders ("this drug", "medicine", etc.)

---

### 4. `retrieval/query_rewriter_agent.py` - Query Rewriter

**Purpose:** Inject detected drug name into vague queries (IMAGE mode only)

**Input:**
- `user_query: str` - Original query (e.g., "what are the uses?")
- `drug: str` - Detected drug name (e.g., "aspirin")

**Output:**
- `str` - Rewritten query with drug name
  - Example: `"What are the uses of Aspirin?"`

**When Used:**
- Only in FLOW 1 (Image mode)
- Only if drug name NOT already in query

**Fallback:**
- If LLM fails: `"{query} about {drug}"`

---

### 5. `retrieval/query_handler_agent.py` - Intent Detector

**Purpose:** Detect user intent(s) from the query

**Input:**
- `query: str` - User query (original or rewritten)

**Output:**
```python
{
    "intents": ["side_effect", "indication"],
    "sub_queries": [...]  # Generated but NOT used in current system
}
```

**Allowed Intents:**

| Intent | Description | Example Query |
|--------|-------------|---------------|
| `description` | General drug info, mechanism | "What is Aspirin?" |
| `indication` | What conditions it treats | "What is Aspirin used for?" |
| `side_effect` | Adverse effects, risks | "Side effects of Aspirin?" |
| `interaction` | Drug-drug interactions | "Can I take Aspirin with Ibuprofen?" |
| `food_interaction` | Drug-food/alcohol interactions | "Can I drink alcohol with Aspirin?" |

**Note:** The `sub_queries` field is populated but **NOT used** in the current system. Only `drugs[0]` (first drug) is used for retrieval.

---

### 6. `retrieval/query_decomposer_agent.py` - Query Decomposer (NEW)

**Purpose:** Decompose complex multi-drug/multi-intent queries into atomic sub-queries

**Input:**
- `query: str` - Original user query
- `drugs: list[str]` - Extracted drug names
- `intents: list[str]` - Detected intents

**Output:**
```python
[
    {
        "sub_query": "What are the uses of paracetamol?",
        "drug": "paracetamol",
        "drugs": ["paracetamol"],
        "intent": "indication"
    },
    {
        "sub_query": "Does paracetamol interact with aspirin?",
        "drug": "paracetamol",
        "drugs": ["paracetamol", "aspirin"],
        "intent": "interaction"
    }
]
```

**Decomposition Cases:**

| Case | Condition | Action |
|------|-----------|--------|
| **A** | 1 drug, 1 intent | No decomposition |
| **B** | 2+ drugs, same intent | Split by drug (except interaction) |
| **C** | 1 drug, 2+ intents | No decomposition |
| **D** | 2+ drugs, 2+ intents | LLM decomposition (mixed) |
| **E1** | Interaction + 2+ drugs | Keep together (all drugs needed) |
| **E2** | Food interaction | Keep together |

**Example Decomposition:**
```
Input:  "What are the side effects of aspirin and ibuprofen?"
Output: [
    {"sub_query": "What are the side effects of aspirin?", "drug": "aspirin", "intent": "side_effect"},
    {"sub_query": "What are the side effects of ibuprofen?", "drug": "ibuprofen", "intent": "side_effect"}
]

Input:  "What are the uses of paracetamol and does it interact with aspirin?"
Output: [
    {"sub_query": "What are the uses of paracetamol?", "drug": "paracetamol", "intent": "indication"},
    {"sub_query": "Does paracetamol interact with aspirin?", "drugs": ["paracetamol", "aspirin"], "intent": "interaction"}
]
```

---

### 6. `retrieval/index_loader.py` - FAISS Index Loader

**Purpose:** Load and cache FAISS indexes + metadata

**Functions:**

| Function | Input | Output |
|----------|-------|--------|
| `get_index(root, name)` | Index root, intent name | `(faiss.Index, list[dict])` or `list[shard_names]` for interaction |
| `load_interaction_shard(root, shard)` | Index root, shard name | `(faiss.Index, list[dict])` |

**Index Structure:**
```
indexes/
├── description/
│   ├── faiss.index    # FAISS index file
│   └── meta.json      # Document metadata (list of dicts)
├── side_effect/
├── indication/
├── food_interaction/
└── interaction_part_000/  # Sharded for large interaction data
    interaction_part_001/
    ...
```

**Document Metadata Format (`meta.json`):**
```json
[
  {
    "id": "abc123...",
    "text": "Side effects of Aspirin include...",
    "metadata": {
      "drug": "aspirin",
      "knowledge_type": "side_effect",
      "source": "MedicineDataset"
    }
  }
]
```

---

### 7. `retrieval/retriever.py` - Vector Search

**Purpose:** Perform similarity search on FAISS index

**Input:**
- `index` - FAISS index object
- `metadata` - List of document dicts
- `query_emb` - Query embedding vector (768-dim float32)
- `top_k` - Number of results to return

**Output:**
```python
[
    {"doc": {...}, "score": 0.85},
    {"doc": {...}, "score": 0.82},
    ...
]
```

**Threshold:** `SIMILARITY_THRESHOLD = 0.6`
- Results below this score are filtered out

---

### 8. `retrieval/interaction_shard_router.py` - Shard Router

**Purpose:** Route drug names to relevant interaction shards using consistent hashing

**Input:**
- `drug: str` - Drug name to route

**Output:**
- `list[str]` - List of shard names to search
  - Example: `["interaction_part_003", "interaction_part_007"]`

**Algorithm:**
- MD5 hash of drug name → index into shard list
- Fanout of 2 (searches 2 shards per drug)

---

### 9. `retrieval/interaction_filter.py` - Interaction Validator

**Purpose:** Verify that a document mentions ALL queried drugs

**Input:**
- `doc_text: str` - Document text
- `drugs: list[str]` - List of drug names

**Output:**
- `bool` - True if ALL drugs appear in doc_text

**Example:**
```python
interaction_involves_all_drugs(
    "Aspirin may interact with Ibuprofen...",
    ["aspirin", "ibuprofen"]
)  # Returns: True
```

---

## 🧮 Models & Technologies

| Component | Technology |
|-----------|------------|
| **LLM** | Llama 3.2 (via Ollama) |
| **Embedding Model** | `intfloat/e5-base-v2` (768-dim) |
| **Vector Store** | FAISS (Facebook AI Similarity Search) |
| **OCR** | Tesseract |
| **Image Processing** | OpenCV |
| **UI Framework** | Streamlit |
| **Language** | Python 3.10+ |

---

## 🚀 Running the Application

### Prerequisites
1. Install Tesseract OCR
2. Install Ollama and pull llama3.2 model
3. Install Python dependencies

### Start the Application
```bash
cd c:\Users\91984\Documents\phase_two
streamlit run UI/app.py
```

### Usage
1. Type a drug-related question in the chat input
2. Optionally upload a drug image in the sidebar
3. Adjust Top-K results slider as needed
4. View results grouped by intent type

---

## ⚠️ Current Limitations

1. ~~**Single Drug Focus:** Only the first extracted drug (`drugs[0]`) is used for retrieval, even if multiple drugs are mentioned in the query.~~ ✅ **FIXED** - Query decomposition now handles multi-drug queries

2. ~~**No Query Decomposition:** The `sub_queries` from `QueryHandlerAgent` are not used. Multi-intent queries are not split.~~ ✅ **FIXED** - New `QueryDecomposerAgent` splits complex queries

3. ~~**No Parallel Retrieval:** Retrieval is sequential, not parallelized across sub-queries.~~ ✅ **FIXED** - Each sub-query is retrieved with proper drug filtering

4. **OCR Quality Dependent:** Image mode accuracy depends on Tesseract OCR quality and image clarity.

5. **LLM Dependency:** Decomposition quality depends on Llama 3.2 model availability and response quality.

---

## 🆕 Query Decomposition Feature

### Problem Solved

**Before (Old System):**
```
Query: "What are the side effects of aspirin and paracetamol?"
→ Only uses drugs[0] (aspirin) for filtering
→ Returns "Aspirin/Paracetamol combination" docs (WRONG!)
→ Paracetamol-specific results are missed
```

**After (New System with Decomposition):**
```
Query: "What are the side effects of aspirin and paracetamol?"
→ Decomposed into:
   1. "What are the side effects of aspirin?" [drug=aspirin]
   2. "What are the side effects of paracetamol?" [drug=paracetamol]
→ Each sub-query retrieved with proper drug filtering
→ Returns SEPARATE results for each drug ✅
```

### New Pipeline Flow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                    NEW PIPELINE WITH DECOMPOSITION                           │
└─────────────────────────────────────────────────────────────────────────────┘

User Query: "What are the uses of paracetamol and does it interact with aspirin?"
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 1: Drug Extraction           │
                    │   drugs = ["paracetamol", "aspirin"]│
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 2: Intent Detection          │
                    │   intents = ["indication",          │
                    │              "interaction"]         │
                    └─────────────────┬───────────────────┘
                                      │
                                      ▼
                    ┌─────────────────────────────────────┐
                    │   Step 3: Query Decomposition       │
                    │   (query_decomposer_agent.py)       │
                    │                                     │
                    │   Sub-queries:                      │
                    │   1. "What are the uses of          │
                    │       paracetamol?"                 │
                    │       [drug=paracetamol,            │
                    │        intent=indication]           │
                    │                                     │
                    │   2. "Does paracetamol interact     │
                    │       with aspirin?"                │
                    │       [drugs=[paracetamol, aspirin],│
                    │        intent=interaction]          │
                    └─────────────────┬───────────────────┘
                                      │
                    ┌─────────────────┴─────────────────┐
                    │                                   │
                    ▼                                   ▼
    ┌───────────────────────────┐     ┌───────────────────────────┐
    │   Sub-query 1 Retrieval   │     │   Sub-query 2 Retrieval   │
    │                           │     │                           │
    │   Index: indication       │     │   Index: interaction      │
    │   Filter: paracetamol     │     │   Filter: paracetamol     │
    │                           │     │           AND aspirin     │
    │   Results: paracetamol    │     │   Results: interaction    │
    │   indication docs ✅      │     │   between both drugs ✅   │
    └───────────────┬───────────┘     └───────────────┬───────────┘
                    │                                 │
                    └─────────────┬───────────────────┘
                                  │
                                  ▼
                    ┌─────────────────────────────────────┐
                    │   AGGREGATED RESULTS                │
                    │                                     │
                    │   {                                 │
                    │     "sub_queries": [                │
                    │       {                             │
                    │         "sub_query": "uses of...",  │
                    │         "drug": "paracetamol",      │
                    │         "intent": "indication",     │
                    │         "docs": [...]               │
                    │       },                            │
                    │       {                             │
                    │         "sub_query": "interact...", │
                    │         "drugs": ["paracetamol",    │
                    │                   "aspirin"],       │
                    │         "intent": "interaction",    │
                    │         "docs": [...]               │
                    │       }                             │
                    │     ]                               │
                    │   }                                 │
                    └─────────────────────────────────────┘
```

### UI Display Modes

The UI now supports two display modes (selectable in sidebar):

**1. By Sub-Query (Default):**
```
📋 What are the uses of paracetamol?
🎯 Intent: indication | 💊 Drug: paracetamol
▼ Result 1
▼ Result 2
─────────────────────────────
📋 Does paracetamol interact with aspirin?
🎯 Intent: interaction | 💊 Drug: paracetamol
▼ Result 1
▼ Result 2
```

**2. By Intent (Legacy):**
```
### Indication
• Result 1 text...
• Result 2 text...

### Interaction
• Result 1 text...
• Result 2 text...
```

### Test Queries

**Multi-drug, Same Intent:**
```
What are the side effects of aspirin and ibuprofen?
Tell me the uses of metformin, glipizide, and insulin.
```

**Multi-drug, Multi-intent (Mixed):**
```
What are the uses of paracetamol and does it interact with aspirin?
What is metformin used for and what are the side effects of glipizide?
```

**Interaction Queries:**
```
Does aspirin interact with ibuprofen?
Can I take metformin and glipizide together?
```

**Food Interaction:**
```
Can I take metformin with alcohol?
Should I avoid grapefruit with atorvastatin?
```

**Stress Tests:**
```
What are the side effects of aspirin, does ibuprofen interact with warfarin, and what is metformin used for?
```

---

## 📊 Data Flow Summary

```
USER INPUT
    │
    ├── Text Query: "What are the side effects of Aspirin and Ibuprofen?"
    │
    └── Optional: Drug Image (aspirin_box.jpg)
           │
           ▼
    ┌─────────────────┐
    │   UI/app.py     │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────────────────────────┐
    │   full_retrieval_pipeline.py        │
    │                                     │
    │   ┌─────────────────────────────┐   │
    │   │ 1. Drug Extraction          │   │
    │   │    drugs = [aspirin,        │   │
    │   │             ibuprofen]      │   │
    │   └─────────────────────────────┘   │
    │                                     │
    │   ┌─────────────────────────────┐   │
    │   │ 2. Intent Detection         │   │
    │   │    intents = [side_effect]  │   │
    │   └─────────────────────────────┘   │
    │                                     │
    │   ┌─────────────────────────────┐   │
    │   │ 3. Query Decomposition      │   │
    │   │    sub_queries = [          │   │
    │   │      "side effects aspirin" │   │
    │   │      "side effects ibuprof" │   │
    │   │    ]                        │   │
    │   └─────────────────────────────┘   │
    │                                     │
    │   ┌─────────────────────────────┐   │
    │   │ 4. Per-SubQuery Retrieval   │   │
    │   │    For each sub-query:      │   │
    │   │    • Embed sub-query        │   │
    │   │    • Search FAISS index     │   │
    │   │    • Filter by target drug  │   │
    │   └─────────────────────────────┘   │
    └────────┬────────────────────────────┘
             │
             ▼
    ┌─────────────────┐
    │   FAISS Indexes │
    │   (indexes/)    │
    └────────┬────────┘
             │
             ▼
    ┌─────────────────────────────────────┐
    │   RESULTS                           │
    │   {                                 │
    │     "sub_queries": [                │
    │       {                             │
    │         "sub_query": "side effects  │
    │                       of aspirin",  │
    │         "drug": "aspirin",          │
    │         "docs": [...]               │
    │       },                            │
    │       {                             │
    │         "sub_query": "side effects  │
    │                       of ibuprofen",│
    │         "drug": "ibuprofen",        │
    │         "docs": [...]               │
    │       }                             │
    │     ]                               │
    │   }                                 │
    └─────────────────────────────────────┘
```

---

## 📝 License

This project is for educational purposes only. Not intended for clinical use.
