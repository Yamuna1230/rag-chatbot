"""Run the test questions and write test_report.md and test_results.csv.

Usage:  python evaluate.py --provider Groq --model openai/gpt-oss-120b
        python evaluate.py --retrieval-only      (no LLM or API key needed)
"""
import argparse
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

import rag

load_dotenv()

HERE = Path(__file__).parent


def run(index, provider, model, k=4, min_score=0.25, retrieval_only=False, delay=0.0):
    tests = pd.read_csv(HERE / "test_questions.csv", keep_default_na=False)
    rows = []
    for t in tests.to_dict("records"):
        if retrieval_only:
            actual, hits = "(not generated)", index.retrieve(t["question"], k)
        else:
            try:
                actual, hits = rag.answer(index, t["question"], provider, model, k, min_score)
            except Exception as e:  # keep going so one failure doesn't lose the run
                actual, hits = f"ERROR: {e}", []
            time.sleep(delay)

        ids = [str(index.df.iloc[h["row"]].get("id", h["row"])) for h in hits]
        expected_id = str(t["source_id"])
        rank = ids.index(expected_id) + 1 if expected_id in ids else None

        if retrieval_only:
            verdict = "-"
        elif actual.startswith("ERROR"):
            verdict = "ERROR"
        elif t["type"] == "out-of-dataset":
            verdict = "PASS" if actual == rag.REFUSAL else "FAIL"
        else:
            keywords = t["keywords"].lower().split("|")
            plain = actual.lower().replace(",", "").replace("\u202f", " ").replace("\xa0", " ")
            verdict = "PASS" if all(w in plain for w in keywords) else "CHECK"

        rows.append({
            "type": t["type"], "question": t["question"], "expected": t["expected"],
            "actual": actual, "source_id": expected_id, "retrieved_ids": " ".join(ids),
            "rank": rank, "top_score": round(hits[0]["score"], 3) if hits else None,
            "verdict": verdict,
        })
    return pd.DataFrame(rows)


def summary(results):
    inside = results[results["type"] != "out-of-dataset"]
    lines = [
        f"Retrieval hit@1: {(inside['rank'] == 1).sum()}/{len(inside)}",
        f"Retrieval hit@k: {inside['rank'].notna().sum()}/{len(inside)}",
    ]
    if (results["verdict"] != "-").any():
        lines.append(f"Answers passing the automatic check: {(results['verdict'] == 'PASS').sum()}/{len(results)}")
    return lines


def to_markdown(results, label):
    cell = lambda v: str(v).replace("|", "\\|").replace("\n", " ")
    out = ["# Test report", "", f"Model: {label}. Embeddings: {rag.EMBED_MODEL}.", ""]
    out += [f"- {line}" for line in summary(results)]
    out += ["", "| # | Type | Question | Expected | Actual | Auto check | Grounded? (verify by hand) |",
            "|---|---|---|---|---|---|---|"]
    for n, r in enumerate(results.to_dict("records"), 1):
        out.append("| " + " | ".join(cell(v) for v in (
            n, r["type"], r["question"], r["expected"], r["actual"], r["verdict"], "")) + " |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    from sentence_transformers import SentenceTransformer

    p = argparse.ArgumentParser()
    p.add_argument("--provider", default="Groq", choices=list(rag.MODELS))
    p.add_argument("--model")
    p.add_argument("--retrieval-only", action="store_true")
    p.add_argument("--delay", type=float, default=3.0, help="seconds between LLM calls (rate limits)")
    args = p.parse_args()
    model = args.model or rag.MODELS[args.provider][0]

    index = rag.RAGIndex(rag.load_dataset(HERE / "data" / "college_faq.csv"),
                         SentenceTransformer(rag.EMBED_MODEL))
    results = run(index, args.provider, model, retrieval_only=args.retrieval_only,
                  delay=0 if args.retrieval_only else args.delay)
    print("\n".join(summary(results)))
    if args.retrieval_only:
        print(results[["question", "rank", "top_score"]].to_string(index=False))
    else:
        results.to_csv(HERE / "test_results.csv", index=False)
        (HERE / "test_report.md").write_text(to_markdown(results, f"{args.provider} / {model}"), encoding="utf-8")
        print("Wrote test_report.md and test_results.csv")
