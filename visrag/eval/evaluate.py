"""JSONL rows: question, document_id, relevant_pages (1-based), optional reference_answer."""
import argparse, csv, json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from backend import core

def metrics(ranked, relevant, k=5):
    rel, top = set(relevant), ranked[:k]
    first = next((i for i, p in enumerate(top, 1) if p in rel), 0)
    return {"hit@5": float(first > 0), "recall@5": len(rel & set(top)) / len(rel), "mrr@5": 1 / first if first else 0.0}

def main():
    a = argparse.ArgumentParser()
    a.add_argument("dataset")
    a.add_argument("--out", default="eval/results")
    args = a.parse_args()
    rows = [json.loads(l) for l in open(args.dataset, encoding="utf-8") if l.strip()]
    if not rows:
        sys.exit("Empty dataset")
    summary = {}
    for mode in ("text", "visual", "hybrid"):
        got = []
        for r in rows:
            t = time.perf_counter()
            res, warnings = core.retrieve(r["question"], [r["document_id"]], mode)
            if warnings:
                sys.exit(warnings[0])  # never score a degraded run
            ms = (time.perf_counter() - t) * 1000
            got.append({**metrics([p["page"] for p in res], r["relevant_pages"]), "latency_ms": ms})
        summary[mode] = {k: sum(g[k] for g in got) / len(got) for k in got[0]}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {"dataset": args.dataset, "questions": len(rows), "modes": summary,
              "hybrid_minus_text_hit@5_pp": 100 * (summary["hybrid"]["hit@5"] - summary["text"]["hit@5"])}
    (out / "results.json").write_text(json.dumps(report, indent=2))
    with open(out / "results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, ["mode", *summary["text"]])
        w.writeheader()
        w.writerows({"mode": m, **v} for m, v in summary.items())
    print(json.dumps(report, indent=2))

if __name__ == "__main__":
    main()
