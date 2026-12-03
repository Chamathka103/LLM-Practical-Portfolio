#Compare retrieval success and latency on 9 multilingual questions.
from collections import defaultdict
import csv
from pathlib import Path
from time import perf_counter

from multilingual_rag import MODES, retrieve_documents

BASE = Path(__file__).resolve().parent
RESULTS = BASE / "results"
RESULTS.mkdir(exist_ok=True)

with (BASE / "evaluation_questions.csv").open(encoding="utf-8-sig", newline="") as f:
    questions = list(csv.DictReader(f))

rows = []
for item in questions:
    for mode in MODES:
        start = perf_counter()
        docs, english = retrieve_documents(item["question"], mode)
        latency = round(perf_counter() - start, 3)
        expected_page = int(item["expected_page"])
        pages = [int(doc.metadata.get("page", -1)) + 1 for doc in docs]
        hit = int(expected_page in pages)
        rows.append({
            "language": item["language"], "question": item["question"],
            "method": mode, "expected_page": expected_page,
            "retrieved_pages": ";".join(map(str, pages)),
            "hit_at_4": hit, "latency_seconds": latency,
            "english_query": english,
        })
        print(f'{item["language"]:7} | {mode:22} | hit={hit} | {latency:.2f}s')

output = RESULTS / "retrieval_results.csv"
with output.open("w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

summary = defaultdict(list)
for row in rows:
    summary[(row["method"], row["language"])].append(row)

print("\nSummary (retrieval Hit@4; higher is better):")
for (mode, language), group in summary.items():
    accuracy = sum(r["hit_at_4"] for r in group) / len(group)
    mean_time = sum(r["latency_seconds"] for r in group) / len(group)
    print(f"{mode} / {language}: {accuracy:.0%}  |  mean {mean_time:.2f}s")
print("\nSaved:", output)
print("Note: Hit@4 measures whether the reference page was retrieved, not answer correctness.")
