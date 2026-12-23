# VisRAG: Visual Document Intelligence

```
PDF -> text blocks + boxes -> BM25 ----------\
    -> page + patch images -> CLIP ViT-B/32 --> RRF by page -> top 5 -> Ollama -> cited answer
```

## Setup (Python 3.11/3.12, Node 20+)
Linux/macOS:
```
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```
Windows PowerShell:
```
py -3.12 -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```
Frontend (second terminal): `cd frontend; npm install; npm run dev`, then open http://localhost:5173

## Models
- CLIP (`clip-ViT-B-32`, about 600 MB) downloads on the first upload.
- Answers are optional: install Ollama, then `ollama pull llava:7b`. Retrieval works without it.
- `.env.example` lists settings. It is not auto-loaded: set them in your shell, or add `--env-file .env` to uvicorn.

## API
- `POST /documents` (multipart `file`), `GET /documents`, `GET /documents/{id}`, `DELETE /documents/{id}`
- `POST /query` with `{"question": "...", "document_ids": ["..."], "mode": "hybrid|text|visual"}`

## Evaluation and tests
```
python eval/make_sample.py          # synthetic PDF + 2 questions; NOT a benchmark
python eval/evaluate.py eval/synthetic.jsonl
python -m pytest tests
```
Results go to `eval/results/` (JSON and CSV).

External benchmark adapter: upload each PDF, record the returned id, and write one JSON line per question:
`{"question": "...", "document_id": "<id>", "relevant_pages": [3], "reference_answer": "optional"}`.
Pages are 1-based. `reference_answer` is not scored. Follow the benchmark's license.

## Limitations
- No OCR: scanned pages rely on CLIP and on the vision model.
- CLIP reads small text and numbers poorly; visual boxes are coarse grid patches.
- LLaVA can misread charts and ignore citation rules. Citation IDs are checked, claims are not.
- Indexing runs inside the upload request. Single local user, no authentication.
- The theme follows the system light/dark setting.

## Troubleshooting
- "text only": CLIP failed to load. Check network and disk space, then upload the file again.
- "Generation unavailable": check that `ollama serve` is running and the model is pulled.
- Slow answers: CPU inference with five images can take minutes; the request times out at 180 s.
