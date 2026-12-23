"""Creates SYNTHETIC sample.pdf (table + chart), indexes it and writes synthetic.jsonl."""
import json, sys
from pathlib import Path
import pymupdf
root = Path(__file__).parents[1]
sys.path.insert(0, str(root))
from backend import core

d = pymupdf.open()
p = d.new_page()
p.insert_text((60, 70), "SYNTHETIC DATA: regional sales table", fontsize=16)
for r, row in enumerate([("Region", "Units", "Returns"), ("North", "120", "4"), ("South", "310", "9"), ("East", "95", "2")]):
    for c, v in enumerate(row):
        cell = pymupdf.Rect(60+c*130, 100+r*30, 190+c*130, 130+r*30)
        p.draw_rect(cell)
        p.insert_text((cell.x0+8, cell.y0+20), v)
p = d.new_page()
p.insert_text((60, 70), "SYNTHETIC DATA: quarterly revenue chart", fontsize=16)
for i, v in enumerate([80, 140, 110, 220]):
    x = 80 + i*100
    p.draw_rect(pymupdf.Rect(x, 400-v, x+60, 400), fill=(0.1, 0.45, 0.6))
    p.insert_text((x+20, 420), f"Q{i+1}")
    p.insert_text((x+18, 392-v), str(v))
data = d.tobytes(no_new_id=True)
(root / "eval/sample.pdf").write_bytes(data)
doc = core.ingest(data, "sample.pdf")
rows = [("Which region sold the most units?", [1]), ("Which quarter had the highest revenue in the chart?", [2])]
(root / "eval/synthetic.jsonl").write_text("".join(json.dumps({"question": q, "document_id": doc["id"], "relevant_pages": r}) + "\n" for q, r in rows))
print(doc)
