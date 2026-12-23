<div align="center">

# VisRAG — Visual Document Intelligence

### Multimodal Retrieval-Augmented Generation for PDF Question Answering

**Text Retrieval · Visual Embeddings · Hybrid Ranking · Grounded Generation**

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![React](https://img.shields.io/badge/Frontend-React.js-61DAFB?logo=react&logoColor=black)](https://react.dev/)
[![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?logo=typescript&logoColor=white)](https://www.typescriptlang.org/)
[![CLIP](https://img.shields.io/badge/Embeddings-CLIP%20ViT--B%2F32-orange)](https://github.com/openai/CLIP)
[![LLaVA](https://img.shields.io/badge/VLM-LLaVA--7B-purple)](https://llava-vl.github.io/)
[![Ollama](https://img.shields.io/badge/Inference-Ollama-black)](https://ollama.com/)

*Ask questions across text, figures, charts and tables — with answers
traceable to their original PDF regions.*

</div>

---

## Overview

Traditional text-only RAG pipelines discard critical information embedded
in visual document elements such as charts, diagrams, tables and figures.

**VisRAG** addresses this limitation through a dual-retriever architecture
that combines sparse lexical retrieval with dense visual retrieval.

The system indexes PDF text blocks and visual patches independently,
fuses their rankings using Reciprocal Rank Fusion (RRF), and passes
the most relevant evidence to LLaVA-7B for grounded answer synthesis.

A React-based document viewer enables users to inspect the original
source pages and highlighted evidence regions.

## Key Features

- **Multimodal PDF ingestion** — Extract text blocks, bounding boxes,
  page images and overlapping visual patches.
- **BM25 sparse retrieval** — Retrieve exact terminology, identifiers,
  numerical references and domain-specific keywords.
- **CLIP visual retrieval** — Match natural-language queries against
  document images using a shared image-text embedding space.
- **Hybrid rank fusion** — Combine heterogeneous retrieval rankings
  using Reciprocal Rank Fusion.
- **Vision-language generation** — Generate evidence-grounded answers
  using LLaVA-7B through Ollama.
- **Source-level provenance** — Navigate directly to cited PDF pages
  and highlight the corresponding evidence regions.
- **Retrieval benchmarking** — Compare text-only, visual-only and
  hybrid retrieval using Hit@5, Recall@5, MRR@5 and latency.
- **Local inference** — Run the pipeline without paid LLM APIs.

## System Architecture

```mermaid
flowchart TD
    A[PDF Document] --> B[PyMuPDF Ingestion]

    B --> C[Text Blocks + Bounding Boxes]
    B --> D[Page Images + Overlapping Patches]

    C --> E[BM25 Sparse Index]
    D --> F[CLIP Image Encoder]
    F --> G[Visual Embedding Index]

    Q[User Question] --> H[Query Processing]
    H --> E
    H --> I[CLIP Text Encoder]
    I --> G

    E --> J[Text Candidates]
    G --> K[Visual Candidates]

    J --> L[Reciprocal Rank Fusion]
    K --> L

    L --> M[Top-5 Unique Pages]
    M --> N[LLaVA-7B via Ollama]
    N --> O[Grounded Answer + Citations]

    M --> P[Source Evidence]
    O --> R[React Interface]
    P --> R
    R --> S[PDF Viewer + Bounding Box Highlights]
```

## Technology Stack

| Layer | Technology |
|---|---|
| Backend | Python, FastAPI, Pydantic |
| PDF Processing | PyMuPDF |
| Sparse Retrieval | BM25, rank-bm25 |
| Visual Embeddings | CLIP ViT-B/32, Sentence Transformers |
| Rank Fusion | Reciprocal Rank Fusion (RRF) |
| Vector Similarity | NumPy, Cosine Similarity |
| Persistence | SQLite, Local Filesystem |
| Answer Generation | LLaVA-7B, Ollama |
| Frontend | React.js, TypeScript, Vite, Tailwind CSS |
| Document Viewer | PDF.js |
| Evaluation | Python, JSON, CSV, Pytest |

---

## How It Works

### 1. Multimodal Document Ingestion

Each uploaded PDF is processed into two complementary representations.

| Text representation | Visual representation |
|---|---|
| Extracted text blocks | Rendered page images |
| Text chunks | Overlapping image patches |
| Page numbers | Page numbers |
| Bounding boxes | Patch coordinates |
| Document identifiers | Document identifiers |

Spatial metadata is preserved throughout ingestion so that retrieved
evidence can be mapped back to its original location.

### 2. Dual Retrieval Pipeline

**BM25 — Sparse lexical retrieval**

BM25 ranks text chunks based on term relevance, making it effective
for exact matches involving technical terminology, identifiers and
specific document references.

**CLIP — Dense visual retrieval**

CLIP encodes image patches and user queries into a shared embedding
space. L2-normalized embeddings are ranked using cosine similarity.

\[
\text{Similarity}(q,v)=
\frac{q\cdot v}{\|q\|\|v\|}
\]

This enables visual evidence retrieval even when relevant information
is not represented adequately in extracted text.

### 3. Reciprocal Rank Fusion

BM25 relevance scores and CLIP cosine similarities have different
numerical distributions. Directly adding them can introduce ranking
bias.

VisRAG instead combines their rankings using RRF:

\[
\text{RRF}(d)=\sum_{i=1}^{m}
\frac{1}{k+\text{rank}_i(d)}
\]

Where:

- `d` — candidate document page
- `m` — number of retrievers
- `k = 60` — rank smoothing constant
- `rank_i(d)` — one-based rank from retriever `i`

The pipeline retrieves up to 20 candidates per modality, aggregates
evidence by page, and returns the five highest-ranked unique pages.

### 4. Grounded Answer Synthesis

Retrieved text and visual evidence are passed to LLaVA-7B through
Ollama.

The generation layer:

- Produces answers conditioned on retrieved evidence.
- References source identifiers such as `[S1]` and `[S2]`.
- Checks that citation identifiers correspond to retrieved sources.
- Reports insufficient evidence when appropriate.
- Returns retrieval results independently when generation is unavailable.

### 5. Source-Level Provenance

The frontend connects generated citations to the original PDF.

Selecting a citation opens the corresponding page and highlights
the retrieved text region or visual patch.

This makes answers inspectable rather than relying solely on
the generated response.

---

## Retrieval Modes

| Mode | BM25 | CLIP | Use Case |
|---|:---:|:---:|---|
| Text | Yes | No | Exact terminology and textual questions |
| Visual | No | Yes | Figures, charts and visual layouts |
| Hybrid | Yes | Yes | Mixed-modality document questions |

Switch between retrieval modes to compare evidence selection
under identical document and query conditions.

---

## Evaluation & Benchmarking

The evaluation framework compares text-only, visual-only and
hybrid retrieval against page-level relevance labels.

### Metrics

| Metric | Purpose |
|---|---|
| Hit@5 | Fraction of queries with at least one relevant page in the top five |
| Recall@5 | Fraction of relevant pages retrieved in the top five |
| MRR@5 | Reciprocal rank of the first relevant result, averaged across queries |
| Retrieval Latency | Time required to retrieve and rank evidence |
| Delta Hit@5 | Absolute improvement over the text-only baseline |

### Benchmark Workflow

```text
Evaluation Dataset
       |
       +--> BM25 Text Retrieval
       |
       +--> CLIP Visual Retrieval
       |
       +--> Hybrid RRF Retrieval
                  |
            Metric Calculation
                  |
            JSON / CSV Reports
```

All retrieval modes are evaluated using the same questions,
document collection and relevance labels.

**Absolute improvement in percentage points:**

```text
Delta Hit@5 = (Hybrid Hit@5 - Text Hit@5) × 100
```

### Run Evaluation

```bash
python eval/make_sample.py
python eval/evaluate.py eval/synthetic.jsonl
```

Reports are exported to:

```text
eval/results/
```

The included synthetic fixture validates pipeline functionality.
It is not a substitute for an external benchmark.

### External Benchmark Integration

The evaluator accepts JSONL datasets with the following schema:

```json
{
  "question": "What is the revenue shown in the chart?",
  "document_id": "document_uuid",
  "relevant_pages": [3, 5],
  "reference_answer": "Optional reference answer"
}
```

Page numbers are 1-based.

To evaluate an external benchmark, ingest its PDFs, map document
identifiers and import the ground-truth page relevance annotations.

---

## Example Use Case

**Question**

> Which product category generated the highest revenue according
> to the chart on the financial performance page?

**Text-only retrieval**

May retrieve surrounding paragraphs without capturing the
underlying chart.

**Visual retrieval**

Identifies visually relevant page regions containing the chart.

**Hybrid retrieval**

Combines textual context with visual evidence before passing
the selected sources to the vision-language model.

**Answer provenance**

The generated response references the relevant source page,
which can be inspected directly in the PDF viewer.

---

## Getting Started

### Prerequisites

- Python 3.11 or 3.12
- Node.js 20+
- npm
- Ollama (optional, for answer generation)
- Internet access for initial model downloads

### Backend — Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

### Backend — Windows PowerShell

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

### Frontend

Open a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the application at:

**http://localhost:5173**

Interactive API documentation:

**http://localhost:8000/docs**

### Model Setup

| Model | Purpose | Requirement |
|---|---|---|
| CLIP ViT-B/32 | Visual and query embeddings | Visual retrieval |
| LLaVA-7B | Multimodal answer synthesis | Optional generation |
| BM25 | Lexical text retrieval | No pretrained model |

CLIP downloads automatically during initial visual indexing.

To enable answer generation:

```bash
ollama pull llava:7b
ollama serve
```

Retrieval remains available without Ollama.

---

## API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/documents` | Upload and index a PDF |
| `GET` | `/documents` | List indexed documents |
| `GET` | `/documents/{id}` | Retrieve document metadata |
| `DELETE` | `/documents/{id}` | Delete a document |
| `POST` | `/query` | Retrieve evidence and generate an answer |

### Query Example

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "Which category has the highest revenue?",
    "document_ids": ["document_uuid"],
    "mode": "hybrid"
  }'
```

### Query Modes

```json
{
  "mode": "hybrid"
}
```

Supported values: `text`, `visual`, `hybrid`.

---

## Testing

```bash
python -m pytest tests
```

The test suite covers:

- Reciprocal Rank Fusion.
- Bounding-box coordinate conversion.
- Document-scoped retrieval.
- Retrieval evaluation metrics.
- Mocked model inference.

---

## Configuration

Environment settings are documented in `.env.example`.

To load a local environment file:

```bash
uvicorn backend.main:app --port 8000 --env-file .env
```

Model inference and indexing performance depend on available
CPU, GPU, memory and document size.

---

## Design Decisions

| Decision | Rationale |
|---|---|
| BM25 + CLIP | Complementary lexical and visual retrieval |
| RRF instead of raw score addition | Avoids incompatible score distributions |
| Page-level fusion | Combines evidence from both modalities |
| Overlapping image patches | Reduces information loss from fixed image boundaries |
| Local NumPy vector search | Minimizes infrastructure overhead for small collections |
| Spatial metadata preservation | Enables traceable, region-level citations |
| Decoupled retrieval and generation | Allows retrieval evaluation without VLM inference |

---

## Limitations

- Scanned PDFs do not currently use dedicated OCR.
- CLIP may struggle with fine-grained numerical values and small text.
- Visual patch boundaries are grid-based rather than layout-aware.
- LLaVA may misinterpret complex charts or generate unsupported claims.
- Citation validation checks source identifiers, not factual entailment.
- Indexing occurs synchronously during upload.
- Local vector search is intended for small document collections.
- Authentication and multi-tenant isolation are not implemented.

## Future Improvements

- Layout-aware document segmentation.
- OCR and table structure extraction.
- Cross-encoder reranking.
- FAISS or pgvector-backed visual indexing.
- Asynchronous ingestion workers.
- Claim-level citation verification.
- Larger-scale benchmark evaluation.
- GPU-accelerated batch inference.

---

## Project Highlights

**Multimodal Retrieval** — Combines sparse lexical retrieval and
dense visual embeddings in a unified ranking pipeline.

**Grounded Generation** — Uses LLaVA-7B to synthesize answers from
retrieved text and visual evidence.

**Explainable Retrieval** — Exposes page-level rankings,
source modalities and bounding-box provenance.

**Reproducible Evaluation** — Supports controlled comparisons
between text-only, visual-only and hybrid retrieval.

---

<div align="center">

**VisRAG — From document retrieval to evidence-grounded intelligence.**

Built with Python, FastAPI, CLIP, LLaVA and React.js.

</div>
