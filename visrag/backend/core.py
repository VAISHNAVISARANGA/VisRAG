import hashlib, json, os, re, shutil, sqlite3
from pathlib import Path
import numpy as np
import pymupdf
from rank_bm25 import BM25Okapi

DATA = Path(os.getenv("VISRAG_DATA", "data"))
GRID = int(os.getenv("PATCH_GRID", "2"))
OVERLAP = float(os.getenv("PATCH_OVERLAP", "0.15"))
_model = None

def encode(items):
    """CLIP embeddings (text or PIL images), L2-normalised. Loaded lazily, once."""
    global _model
    if _model is None:
        from sentence_transformers import SentenceTransformer
        _model = SentenceTransformer("clip-ViT-B-32")  # picks GPU if present
    return np.asarray(_model.encode(items, batch_size=16, normalize_embeddings=True))

def db():
    DATA.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DATA / "visrag.db")
    c.execute("CREATE TABLE IF NOT EXISTS docs(id TEXT PRIMARY KEY,name TEXT,pages INT,status TEXT,meta TEXT)")
    return c

def docs():
    with db() as c:
        rows = c.execute("SELECT id,name,pages,status FROM docs").fetchall()
    return [dict(zip(("id", "name", "pages", "status"), r)) for r in rows]

def normalize(page, box):
    """Unrotated PDF points (top-left origin) -> [0,1] box on the displayed page."""
    r = (pymupdf.Rect(box) * page.rotation_matrix).normalize()
    w, h = page.rect.width, page.rect.height
    return [max(0, r.x0 / w), max(0, r.y0 / h), min(1, r.x1 / w), min(1, r.y1 / h)]

def patch_boxes(n=GRID, overlap=OVERLAP):
    s, m = 1 / n, overlap / n / 2
    return [[0, 0, 1, 1]] + [[max(0, x*s-m), max(0, y*s-m), min(1, (x+1)*s+m), min(1, (y+1)*s+m)]
                             for y in range(n) for x in range(n)]

def chunks(page, limit=900):
    out = []
    for b in page.get_text("blocks", sort=True):
        text = " ".join(b[4].split())
        if b[6] != 0 or not text:
            continue
        box, p = normalize(page, b[:4]), out[-1] if out else None
        near = p and box[1] - p["box"][3] < 0.025 and box[0] < p["box"][2] and box[2] > p["box"][0]
        if near and len(p["text"]) + len(text) < limit:
            p["text"] += " " + text
            p["box"] = [min(p["box"][0], box[0]), min(p["box"][1], box[1]), max(p["box"][2], box[2]), max(p["box"][3], box[3])]
        else:
            out.append({"text": text, "box": box})
    return out

def crop(path, page, box, width=1000):
    with pymupdf.open(path) as d:
        p = d[page - 1]
        w, h = p.rect.width, p.rect.height
        clip = pymupdf.Rect(box[0]*w, box[1]*h, box[2]*w, box[3]*h) * p.derotation_matrix
        z = width / max((box[2]-box[0])*w, 1)
        return p.get_pixmap(matrix=pymupdf.Matrix(z, z), clip=clip.normalize())

def ingest(data: bytes, name: str):
    doc_id = hashlib.sha256(data + f"{GRID},{OVERLAP}".encode()).hexdigest()[:16]
    for d in docs():
        if d["id"] == doc_id and d["status"] == "ready":
            return d  # unchanged: skip re-indexing
    folder = DATA / doc_id
    folder.mkdir(parents=True, exist_ok=True)
    pdf = folder / "original.pdf"
    pdf.write_bytes(data)
    try:
        with pymupdf.open(pdf) as d:
            if d.needs_pass:
                raise ValueError("Encrypted PDFs are not supported")
            text = [{"id": f"{doc_id}:{i+1}:t{j}", "doc_id": doc_id, "page": i+1, **c}
                    for i, p in enumerate(d) for j, c in enumerate(chunks(p))]
            n = d.page_count
    except Exception:
        shutil.rmtree(folder)
        raise
    visual = [{"id": f"{doc_id}:{i}:v{j}", "doc_id": doc_id, "page": i, "box": b}
              for i in range(1, n+1) for j, b in enumerate(patch_boxes())]
    status = "ready"
    try:
        vecs = []
        for s in range(0, len(visual), 16):
            imgs = [crop(pdf, v["page"], v["box"], 448).pil_image() for v in visual[s:s+16]]
            vecs.append(encode(imgs))
        np.save(folder / "visual.npy", np.vstack(vecs))
    except Exception as e:
        print("Visual indexing failed:", e)
        status = "text_only"  # re-upload to retry
    with db() as c:
        c.execute("REPLACE INTO docs VALUES(?,?,?,?,?)", (doc_id, name, n, status, json.dumps({"text": text, "visual": visual})))
    return {"id": doc_id, "name": name, "pages": n, "status": status}

def load(ids):
    text, visual, vecs = [], [], []
    with db() as c:
        for i in ids:
            row = c.execute("SELECT meta FROM docs WHERE id=?", (i,)).fetchone()
            if not row:
                raise KeyError(i)
            m = json.loads(row[0])
            text += m["text"]
            if (DATA / i / "visual.npy").exists():
                visual += m["visual"]
                vecs.append(np.load(DATA / i / "visual.npy"))
    return text, visual, np.vstack(vecs) if vecs else None

def tokens(s):
    return re.findall(r"\w+", s.lower())

def bm25(query, chunks_, k=20):
    corpus, q = [tokens(c["text"]) for c in chunks_], tokens(query)
    if not any(corpus) or not q:
        return []
    scores = BM25Okapi(corpus).get_scores(q)
    hits = [(float(s), c) for s, c, t in zip(scores, chunks_, corpus) if set(q) & set(t)]
    return [{**c, "score": s} for s, c in sorted(hits, key=lambda x: -x[0])[:k]]

def fuse(rankings, k=5):
    """RRF over pages. rankings = {modality: hits best-first}. A page counts once per retriever."""
    pages = {}
    for mod, hits in rankings.items():
        rank = 0
        for h in hits:
            key = (h["doc_id"], h["page"])
            p = pages.setdefault(key, {"doc_id": key[0], "page": key[1], "score": 0.0, "ranks": {}, "evidence": {}})
            if mod not in p["ranks"]:
                rank += 1
                p["ranks"][mod] = rank
                p["score"] += 1 / (60 + rank)
                p["evidence"][mod] = {"box": h["box"], "text": h.get("text", ""), "score": h["score"]}
    return sorted(pages.values(), key=lambda p: (-p["score"], p["doc_id"], p["page"]))[:k]

def retrieve(query, ids, mode="hybrid"):
    text, visual, vecs = load(ids)
    rankings, warnings = {}, []
    if mode != "visual":
        rankings["text"] = bm25(query, text)
    if mode != "text":
        try:
            if vecs is None:
                raise RuntimeError("no visual index")
            sims = vecs @ encode([query])[0]
            rankings["visual"] = [{**visual[i], "score": float(sims[i])} for i in np.argsort(-sims)[:20]]
        except Exception as e:
            warnings.append(f"Visual retrieval unavailable: {e}")
    return fuse(rankings), warnings
