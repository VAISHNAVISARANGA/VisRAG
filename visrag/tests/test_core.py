import numpy as np, pymupdf, pytest
from backend import core
from eval.evaluate import metrics

def test_rrf_counts_page_once_per_retriever():
    h = lambda page: {"doc_id": "a", "page": page, "box": [0, 0, 1, 1], "score": 1}
    top = core.fuse({"text": [h(1), h(1), h(2)], "visual": [h(2)]})
    assert top[0]["page"] == 2
    assert top[0]["score"] == pytest.approx(1/62 + 1/61)
    assert top[1]["score"] == pytest.approx(1/61)

def test_rotated_coordinates():
    p = pymupdf.open().new_page(width=200, height=400)
    assert core.normalize(p, (0, 0, 100, 100)) == [0, 0, .5, .25]
    p.set_rotation(90)
    assert core.normalize(p, (0, 0, 100, 100)) == [.75, 0, 1, .5]

def test_document_scope(tmp_path, monkeypatch):
    monkeypatch.setattr(core, "DATA", tmp_path)
    monkeypatch.setattr(core, "encode", lambda x: np.ones((len(x), 4)) / 2)
    ids = []
    for word in ("apple", "banana"):
        d = pymupdf.open()
        d.new_page().insert_text((50, 50), word)
        ids.append(core.ingest(d.tobytes(), word)["id"])
    for mode in ("text", "visual", "hybrid"):
        res, _ = core.retrieve("apple banana", ids[:1], mode)
        assert {r["doc_id"] for r in res} == {ids[0]}

def test_metrics():
    assert metrics([3, 1, 2], [1, 9]) == {"hit@5": 1, "recall@5": .5, "mrr@5": .5}
