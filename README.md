# Major Project - Team Sisyphus
- Pratyush Jena
- Swaroop C

# Medical RAG Pipeline (Anatomy & Physiology) - Mid-Submission

A production-ready Retrieval-Augmented Generation (RAG) pipeline for undergraduate-level human Anatomy & Physiology content, based on OpenStax A&P 2e materials.

## Key Features

- **Heterogeneous data ingestion** — PDF, DOCX, PPTX, Markdown, and TXT formats
- **Content preprocessing** — Cleaning, normalization, and near-duplicate detection
- **Multi-scale hierarchical chunking** — 2048/512/128-token views with parent-child relationships
- **Dense embeddings** — Multiple sentence-transformer models for comparison
- **FAISS vector indexing** — Fast similarity search at multiple granularities
- **Interactive hierarchical retrieval** — Zoom in/out through document structure
- **Comprehensive evaluation** — Retrieval metrics across models and granularities

---

## Table of Contents

1. [Project Goals](#project-goals)  
2. [Pipeline Overview](#pipeline-overview)  
   - [Step A: Collect & Organize Documents](#step-a-collect--organize-documents)  
   - [Step B: Preprocess & Chunk](#step-b-preprocess--chunk)  
   - [Step C: Embed & Index](#step-c-embed--index)  
   - [Step D: Retrieval & Evaluation](#step-d-retrieval--evaluation)  
3. [Quick Start](#quick-start)  
   - [Environment Setup](#environment-setup)  
   - [Build Indexes](#build-indexes)  
   - [Interactive Retrieval Demo](#interactive-retrieval-demo)  
   - [Offline Retrieval Evaluation](#offline-retrieval-evaluation)  
4. [Repository Structure](#repository-structure)  
   - [Data](#data)  
   - [rag_pipeline/](#rag_pipeline)  
   - [scripts/](#scripts)  
5. [Evaluation Metrics](#evaluation-metrics)  

---

## Project Goals

This project implements a domain-specific RAG system for human anatomy & physiology with the following design principles:

### **Heterogeneous Data Support**
Ingest multiple file formats (PDF, DOCX, PPTX, Markdown, TXT) representing the same source material, enabling comprehensive coverage regardless of export format.

### **Rich Metadata Preservation**
Each chunk maintains structured metadata including:
- Chapter and subject classification
- Book source and timestamp
- Source URLs and document identifiers

Metadata flows through the entire pipeline and persists in the vector index for enhanced retrieval context.

### **High-Quality Context Chunks**
Text undergoes comprehensive preprocessing:
- Content-aware recursive splitting (not blind fixed windows)
- Deduplication using simhash-based similarity detection
- Removal of low-value content (figure captions, boilerplate)
- Whitespace normalization

### **Multi-Granularity Retrieval**
Three hierarchical views of content:
- **`g2048`** — Section-level chunks (~2048 tokens)
- **`g0512`** — Subsection-level chunks (~512 tokens)  
- **`g0128`** — Paragraph/fact-level chunks (~128 tokens)

These views maintain parent-child relationships, enabling deterministic navigation between "big picture" summaries and fine-grained details.

### **Embedding Model Comparison**
Multiple state-of-the-art embedding models indexed in parallel:
- `sentence-transformers/all-mpnet-base-v2`
- `BAAI/bge-small-en-v1.5` & `BAAI/bge-base-en-v1.5`
- `intfloat/e5-base-v2`

Systematic evaluation identifies optimal model-granularity combinations for different query types.

---

## Pipeline Overview

### Step A: Collect & Organize Documents

**Data Directory Structure:**

```text
data/openstax_full/exports/
    pdf/*.pdf        (+ .meta.json)
    docx/*.docx      (+ .meta.json)
    pptx/*.pptx      (+ .meta.json)
    md/*.md          (+ .meta.json)
    txt/*.txt        (+ .meta.json)
    metadata.csv
    metadata.jsonl
```

**Metadata Schema:**

Each `*.meta.json` file contains structured metadata:
- `title` — Document title
- `subject` — Chapter/topic classification  
- `chapter` — Chapter number
- `timestamp` — Creation/modification date
- `source` — Source book (e.g., "OpenStax Anatomy & Physiology 2e")
- `source_url` — Original content URL
- `filename`, `doc_type` — File identifiers

**Document Loading Strategy:**

The loader (`loaders/file_loaders.py`) converts heterogeneous formats into uniform LangChain `Document` objects:
- **PDF** → One Document per page
- **PPTX** → One Document per slide  
- **DOCX** → One Document per file
- **Markdown/TXT** → One Document per file

All metadata from `.meta.json` files is injected into `Document.metadata`, ensuring consistent downstream processing.

### Step B: Preprocess & Chunk

#### **1. Text Cleaning**

Preprocessing pipeline (`preprocess/cleaners.py`) removes noise before indexing:
- Strip low-value text patterns ("Figure 3.2...", "Chapter Review", etc.)
- Normalize whitespace and remove repeated blank lines
- Optional lowercasing for consistency
- Remove boilerplate headers/footers

Cleaning patterns are configurable via regex rules in `config.REMOVE_LINES_REGEXES`.

#### **2. Deduplication**

Simhash-based near-duplicate detection (`preprocess/dedupe.py`) prevents redundant indexing:
- Computes simhash fingerprints for each document
- Groups near-duplicates using Hamming distance threshold
- Retains one representative per cluster

**Benefits:**
- Reduces index size and storage overhead
- Eliminates retrieval spam from duplicate content  
- Prevents redundant context in LLM prompts

#### **3. Hierarchical Chunking**

**Core Architecture:**

Each document undergoes recursive splitting into three granularities:

```
g2048 (section-level)
  ├─ g0512 (subsection-level)
  │   ├─ g0128 (paragraph-level)
  │   └─ g0128
  └─ g0512
      ├─ g0128
      └─ g0128
```

**Chunk Metadata Structure:**

```json
{
  "uid": "<stable_content_hash>",
  "granularity": "g0512",
  "parent_uid": "<parent_chunk_uid>",
  "parent_granularity": "g2048",
  "subject": "Cardiovascular System",
  "chapter": 19,
  "source": "OpenStax A&P 2e"
}
```

**Navigation Maps:**

Two JSON structures enable deterministic hierarchical traversal:

- **`parent_map.json`** — Maps each chunk UID to its parent
- **`children_map.json`** — Maps each chunk UID to its children list

These maps enable "zoom out" (follow `parent_uid`) and "zoom in" (select from `children`) operations without additional searches.

**Content-Aware Splitting:**

Recursive text splitter (`chunkers/recursive.py`) respects document structure:

```python
separators = ["\n## ", "\n### ", "\n\n", ". ", " ", ""]
```

Splitting priority:
1. Markdown headings (`##`, `###`)
2. Paragraph boundaries (`\n\n`)  
3. Sentence endings (`. `)
4. Word boundaries (` `)
5. Character boundaries (fallback)

This ensures chunks break at natural semantic boundaries, not arbitrary character positions.

### Step C: Embed & Index

#### **Embedding Models**

The pipeline supports multiple embedding models (configured in `config.py`):
- `sentence-transformers/all-mpnet-base-v2` (768-dim)
- `BAAI/bge-small-en-v1.5` (384-dim)  
- `BAAI/bge-base-en-v1.5` (768-dim)
- `intfloat/e5-base-v2` (768-dim)

#### **Index Generation Process**

For each **(model, granularity)** combination:

1. **Embed chunks** — `embedding/embedder.py` wraps sentence-transformers models via LangChain interface
2. **Build FAISS index** — `embedding/index_faiss.py` creates efficient similarity search structures
3. **Persist artifacts** — Save index + docstore + metadata

**Output Structure:**

```text
rag_pipeline/artifacts/indexes/<model_name>/<granularity>/
    index.faiss      # FAISS vector index
    index.pkl        # Index configuration
    docstore.pkl     # Document content store
    metadata.json    # Index metadata
```

These indexes enable fast semantic search at inference and evaluation time.

### Step D: Retrieval & Evaluation

#### **Interactive Hierarchical Retrieval**

**Script:** `hierarchical_prompt.py`

```bash
python rag_pipeline/hierarchical_prompt.py
```

**Workflow:**

1. **Query Input** — Enter a natural language question (e.g., "Where is the heart located?")

2. **Select Starting Granularity:**
   - `small` → Search g0128 (paragraph-level chunks)
   - `medium` → Search g0512 (subsection-level chunks)  
   - `large` → Search g2048 (section-level chunks)

3. **Retrieve Best Match** — Semantic similarity search returns most relevant chunk

4. **Navigate Hierarchy:**
   - `out` → Zoom to parent chunk (deterministic via `parent_map.json`)
   - `in` → Zoom to children chunks (via `children_map.json`, selecting most relevant child)
   - `stop` → Exit session

**Example Navigation Path:**
```
Paragraph detail → Zoom out to subsection → Zoom out to full section → Zoom in to different subsection
```

This enables **structured exploration** of document hierarchy, not just flat top-k retrieval.

#### **Offline Retrieval Evaluation**

**Script:** `eval_retrieval.py`

```bash
python rag_pipeline/eval_retrieval.py
```

**Evaluation Process:**

1. **Test Queries** — Curated set of canonical medical questions:
   - "Steps of hemostasis"
   - "Compare CNS vs PNS glial cells"  
   - "Describe cardiac cycle phases"
   - ...and more

2. **Systematic Testing** — For each (model × granularity) combination:
   - Run top-k similarity search
   - Validate presence of expected key terms
   - Compute information retrieval metrics

**Evaluation Outputs:**

```text
rag_pipeline/artifacts/eval/<timestamp>/
    summary.csv      # Aggregated metrics per (model, granularity)
    per_query.csv    # Detailed per-query performance
    hits.csv         # Retrieved chunks with relevance scores
```

---

## Quick Start

### Environment Setup

```bash
# Activate conda environment
conda activate rag_py310

# Install dependencies
pip install -r rag_pipeline/requirements.txt
```

### Build Indexes

```bash
python rag_pipeline/build_index.py
```

**Pipeline Execution:**

1. Load source documents from `data/openstax_full/exports/`
2. Clean and deduplicate content
3. Perform hierarchical chunking (g2048 → g0512 → g0128)
4. Assign stable UIDs and establish parent-child relationships
5. Export navigation maps (`parent_map.json`, `children_map.json`)
6. For each embedding model:
   - Generate embeddings for all chunks
   - Build FAISS indexes for each granularity
   - Save artifacts to `rag_pipeline/artifacts/indexes/`

**Generated Artifacts:**

```text
rag_pipeline/artifacts/
    parent_map.json           # Chunk → parent mapping
    children_map.json         # Chunk → children mapping
    indexes/
        mpnet/                # sentence-transformers/all-mpnet-base-v2
            g0128/
            g0512/
            g2048/
        bge-s/                # BAAI/bge-small-en-v1.5
            ...
        bge-b/                # BAAI/bge-base-en-v1.5
            ...
        e5/                   # intfloat/e5-base-v2
            ...
    eval/                     # Created by eval_retrieval.py
        <timestamp>/
```

### Interactive Retrieval Demo

```bash
python rag_pipeline/hierarchical_prompt.py
```

**Example Session:**

```
Enter query: where is the heart located
Start from [small/medium/large]: small

🔹 Found best small chunk (328a...):
"The heart sits in the mediastinum ..."

Zoom [in/out/stop]: out
🔸 Zoomed out to g0512 (552c...):
"... Thoracic cavity ..."

Zoom [in/out/stop]: out
🔸 Zoomed out to g2048 (552c...):
"... Cardiovascular system overview ..."

Zoom [in/out/stop]: in
🔸 Zoomed in to g0512 (552c...):
"... Anatomy of the pericardial sac ..."

Zoom [in/out/stop]: stop
```

**Navigation Mechanism:**

- **`out`** — Uses stored `parent_uid` for deterministic parent traversal
- **`in`** — Uses `children` list, selecting the most semantically relevant child for the query
- **`stop`** — Exits the session

### Offline Retrieval Evaluation

```bash
python rag_pipeline/eval_retrieval.py
```

**Evaluation Process:**

1. For each (embedding model × granularity) combination
2. Execute predefined medical/anatomy question set
3. Compute IR metrics (Hit@k, MRR, nDCG)
4. Save detailed reports to `rag_pipeline/artifacts/eval/<timestamp>/`

**Output Files:**
- `summary.csv` — Aggregated metrics by model and granularity
- `per_query.csv` — Query-level performance breakdown
- `hits.csv` — Retrieved chunks with relevance annotations

---

## Repository Structure

### `data/`

```text
data/openstax_full/exports/
    pdf/*.pdf        (+ .meta.json)
    docx/*.docx      (+ .meta.json)
    pptx/*.pptx      (+ .meta.json)
    md/*.md          (+ .meta.json)
    txt/*.txt        (+ .meta.json)
    metadata.csv
    metadata.jsonl
```

Source textbooks, chapters, and slides exported in multiple formats. Each file has an accompanying `.meta.json` sidecar file providing structured metadata for downstream processing.

### `rag_pipeline/`

#### **`config.py`**

Central configuration module imported by all pipeline components:

- **Paths** — Data directories and artifact output locations
- **Chunking** — Chunk sizes (2048/512/128) and overlap parameters  
- **Embedding models** — List of models to index
- **Cleaning patterns** — Regex rules for stripping boilerplate (`REMOVE_LINES_REGEXES`)
- **Deduplication** — Simhash Hamming distance thresholds
- **Text normalization** — Lowercasing toggle and whitespace handling

#### **`build_index.py`**

**End-to-end pipeline orchestration script.** Execute this first to build all indexes.

**Pipeline stages:**
1. Load raw documents via `loaders/file_loaders.py`
2. Clean and normalize text content
3. Deduplicate near-identical documents
4. Hierarchically chunk: g2048 → g0512 → g0128
5. Assign stable content-based UIDs
6. Establish parent-child relationships
7. Export `parent_map.json` and `children_map.json`
8. For each embedding model:
   - Generate embeddings for all chunks at all granularities
   - Build and persist FAISS indexes to `artifacts/indexes/`
#### **`hierarchical_prompt.py`**

**Interactive retrieval interface** for exploring document hierarchy.

**Features:**
- Load FAISS indexes (configurable model selection)
- Load navigation maps (`parent_map.json`, `children_map.json`)
- Query at chosen granularity (small/medium/large)
- Navigate hierarchy:
  - **Zoom in** — Descend to children chunks
  - **Zoom out** — Ascend to parent chunk
- Maintains current position context for deterministic navigation (zoom-out → zoom-in returns to same branch)

#### **`eval_retrieval.py`**

**Systematic retrieval evaluation script.**

**Evaluation workflow:**
1. Execute curated biomedical/anatomy question set
2. For each (model × granularity) combination:
   - Retrieve top-k chunks
   - Validate presence of expected key terms
   - Score Hit@k, MRR, nDCG
3. Save detailed reports to `artifacts/eval/<timestamp>/`

Enables quantitative comparison of embedding models and chunk granularities.

#### **`loaders/`**

Document loading and format unification.

**`file_loaders.py`** — Converts heterogeneous file formats to uniform LangChain `Document` objects:

- **Auto-detection** — Identifies format by file extension
- **Format handlers:**
  - **PDF** — `PyPDFLoader` (one Document per page)
  - **PPTX** — `python-pptx` (one Document per slide)
  - **DOCX** — `Docx2txtLoader` (one Document per file)
  - **Markdown/TXT** — Direct read or `UnstructuredMarkdownLoader`
- **Metadata injection** — Loads `.meta.json` sidecars into `Document.metadata`
- **Text normalization** — Whitespace cleanup
- **Output** — `List[Document]` with consistent structure

#### **`preprocess/`**

Text cleaning and deduplication.

**`cleaners.py`** — Text normalization:

- **`normalize_doc_text()`** — Core cleaning function
  - Removes boilerplate (figure captions, "Chapter Review" headers)
  - Collapses extra blank lines
  - Optional lowercasing
- **Configuration** — Cleaning patterns defined in `config.REMOVE_LINES_REGEXES`

**`dedupe.py`** — Near-duplicate detection:

- **Algorithm** — Simhash fingerprinting with Hamming distance threshold
- **Purpose** — Prevents indexing identical content multiple times
- **Benefits** — Reduces noise, storage overhead, and retrieval redundancy

#### **`chunkers/`**

Hierarchical chunking implementation.

**`recursive.py`** — Content-aware text splitting:

- **Base** — Wraps LangChain's `RecursiveCharacterTextSplitter`
- **Configuration** — Chunk sizes (2048/512/128 tokens) with overlap
- **Separator hierarchy:**
  1. Headings (`##`, `###`)
  2. Paragraphs (`\n\n`)
  3. Sentences (`. `)
  4. Words (` `)
  5. Characters (fallback)
- **Advantage** — Respects document structure, not arbitrary character windows

**`hierarchy.py`** — ID assignment and parent-child linking utilities:

- **Status** — Reference implementation; core logic now in `build_index.py`
- **Concept** — Three-level hierarchy: g2048 → g0512 → g0128, with each child recording its parent

#### **`embedding/`**

Embedding generation and vector index creation.

**`embedder.py`** — Embedding model interface:

- **`get_embedder(model_name)`** — Returns LangChain-compatible embedding wrapper
- **Supported models:**
  - `sentence-transformers/all-mpnet-base-v2`
  - `BAAI/bge-small-en-v1.5`
  - `BAAI/bge-base-en-v1.5`
  - `intfloat/e5-base-v2`

**`index_faiss.py`** — FAISS index management:

- **`build_faiss(docs, embedder, out_dir)`** — Generates embeddings, builds FAISS index, persists to disk (includes docstore and metadata)
- **`load_faiss(out_dir, embedder)`** — Loads existing index for querying
- **Storage** — `rag_pipeline/artifacts/indexes/<model>/<granularity>/`

#### **`utils/`**

Shared utility functions.

**`tokens.py`** — Token counting:

- Provides tiktoken-style token length function
- Ensures `chunk_size=512` means ~512 tokens, not characters
- Used by text splitter for accurate chunk sizing

**`uid_tools.py`** — Chunk identifier generation:

- Generates stable content-based hashes for chunk UIDs
- Enables deterministic parent-child linking
- Short hash format for readability

**`io.py`** — File I/O utilities:

- Path manipulation helpers
- File reading/writing abstractions

#### **`artifacts/`**

Pipeline outputs generated by `build_index.py` and `eval_retrieval.py`.

```text
rag_pipeline/artifacts/
    parent_map.json           # Chunk → parent relationships
    children_map.json         # Chunk → children relationships
    indexes/
        <model>/
            g0128/            # Paragraph-level index
            g0512/            # Subsection-level index
            g2048/            # Section-level index
    eval/<timestamp>/
        summary.csv           # Aggregate metrics
        per_query.csv         # Per-query results
        hits.csv              # Retrieved chunks
```

**Navigation Maps:**

- **`parent_map.json`** — Schema: `{ uid: { granularity, parent_uid, parent_granularity } }`
- **`children_map.json`** — Schema: `{ uid: { granularity, children: [child_uid, ...] } }`

These maps enable deterministic hierarchical navigation without re-running global semantic searches.

### `scripts/`

One-time dataset preparation utilities. These scripts build the raw dataset in `data/openstax_full/`.

#### **`fetch_openstax_pages.py`**

Fetches chapter sections from OpenStax A&P 2e and writes raw text/HTML locally.

#### **`clean_openstax_full.py`**

Cleans raw text content:
- Strip navigation elements and UI junk
- Normalize heading formats
- Remove license banners and repeated boilerplate
- Write cleaned `.txt` files to `data/openstax_full/clean/`

#### **`export_varied_formats.py`**

Converts cleaned `.txt` files to multiple export formats:

**Export targets:**
- **PDF** — `reportlab`
- **DOCX** — `python-docx`
- **PPTX** — `python-pptx`
- **Markdown** — With YAML-style metadata header
- **TXT** — With metadata header

**Metadata generation:**
- One `<file>.<ext>.meta.json` per export
- Global `metadata.csv` and `metadata.jsonl` files

This creates the final `data/openstax_full/exports/` structure consumed by the pipeline.

#### **`count_tokens_dir.py`, `counts.py`**

Corpus inspection utilities:
- Count files per format
- Calculate total tokens (tiktoken)
- Measure total storage size

Useful for dataset documentation and scaling analysis.

---

## Evaluation Metrics

The `eval_retrieval.py` script computes standard Information Retrieval (IR) metrics to compare embedding models and chunk granularities.

### **Hit@k**

**Definition:** Did any of the top-k retrieved chunks contain expected keywords/concepts for the query?

**Example:** For query *"Steps of hemostasis"*, did we retrieve at least one chunk discussing hemostasis phases?

**Range:** Binary (0 or 1 per query), aggregated as percentage across queries

### **MRR (Mean Reciprocal Rank)**

**Definition:** How high does the first relevant chunk appear in the ranking?

**Formula:** Average of `1/rank` where `rank` is the position of the first relevant result

**Interpretation:**
- `1.0` — First relevant chunk always at rank 1
- `0.5` — First relevant chunk typically at rank 2
- Lower values indicate relevant results buried deeper in rankings

### **nDCG (Normalized Discounted Cumulative Gain)**

**Definition:** Overall ranking quality, rewarding multiple relevant hits at high positions

**Characteristics:**
- Accounts for graded relevance (not just binary relevant/irrelevant)
- Higher-ranked relevant documents weighted more heavily
- Normalized to [0, 1] range for comparability

### **Evaluation Matrix**

Metrics computed for each combination of:
- **Embedding model:** mpnet, bge-small, bge-base, e5-base
- **Chunk granularity:** g0128, g0512, g2048

**Output files:**
- `summary.csv` — Aggregated metrics per (model, granularity)
- `per_query.csv` — Detailed per-query breakdown
- `hits.csv` — Retrieved chunks with relevance annotations

### **Example Insights**

- *"mpnet at g2048 achieves best Hit@1 and nDCG for cardiovascular queries"*
- *"g0128 struggles with Hit@1 due to overly narrow context missing broader concepts"*
- *"bge-base at g0512 provides optimal balance for multi-system anatomy questions"*


