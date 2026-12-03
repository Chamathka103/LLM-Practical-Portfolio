import csv
import sys
from pathlib import Path

PART1 = Path(__file__).resolve().parent.parent / "Part_01_Basic_RAG"
if not (PART1 / "ingest.py").is_file():
    raise FileNotFoundError("Place Part 2 beside Part_01_Basic_RAG.")
sys.path.insert(0, str(PART1))
from ingest import get_vectorstore  # noqa: E402

BASE = Path(__file__).resolve().parent
MODES = ["Direct multilingual", "Verified English translation", "Combined retrieval"]


def load_questions():
    with (BASE / "evaluation_questions.csv").open(encoding="utf-8-sig", newline="") as f:
        items = list(csv.DictReader(f))
    if not items:
        raise ValueError("evaluation_questions.csv is empty")
    return items


def reference_queries():
    items = load_questions()
    english = {r["fact_id"]: r["question"] for r in items if r["language"] == "English"}
    by_question = {r["question"].strip(): r for r in items}
    return english, by_question


def document_key(doc):
    return (doc.metadata.get("source"), doc.metadata.get("page"), doc.page_content)


def combine_results(first, second, k=4):
    scores, saved = {}, {}
    for ranking in (first, second):
        for rank, doc in enumerate(ranking, 1):
            key = document_key(doc)
            scores[key] = scores.get(key, 0) + 1 / (60 + rank)
            saved[key] = doc
    return [saved[key] for key in sorted(scores, key=scores.get, reverse=True)[:k]]


def retrieve_documents(question, mode="Direct multilingual"):
    if mode not in MODES:
        raise ValueError("Unknown retrieval method")
    english_queries, by_question = reference_queries()
    item = by_question.get(question.strip())
    if not item:
        raise ValueError("Choose a question from evaluation_questions.csv for this controlled demo")
    english = english_queries[item["fact_id"]]
    store = get_vectorstore()
    if mode == "Direct multilingual":
        return store.similarity_search(question, k=4), ""
    translated = store.similarity_search(english, k=4)
    if mode == "Verified English translation":
        return translated, english
    direct = store.similarity_search(question, k=4)
    return combine_results(direct, translated, k=4), english


def answer_question(question, mode="Direct multilingual"):
    _, questions = reference_queries()
    item = questions.get(question.strip())
    if not item:
        raise ValueError("Question not in the controlled evaluation dataset")
    docs, english = retrieve_documents(question, mode)
    expected_page = int(item["expected_page"])
    source_info = [
        {
            "document": doc.metadata.get("filename", "Unknown PDF"),
            "page": int(doc.metadata.get("page", -1)) + 1,
            "excerpt": doc.page_content[:450],
        }
        for doc in docs
    ]
    hit = any(s["page"] == expected_page for s in source_info)
    return {
        "reference_answer": item["reference_answer"] if hit else "",
        "hit": hit,
        "expected_page": expected_page,
        "sources": source_info,
        "translation": english,
    }
