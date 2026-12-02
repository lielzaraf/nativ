"""Evaluate the RAG routing: retrieval and the department choice, separately."""

import csv
import time
from pathlib import Path

from openai import OpenAIError
from pydantic import ValidationError

from nativ.routing import N_SEARCH_RESULTS, choose_department, retrieve_chunks

EVAL_PATH = Path("data/routing_eval.csv")
RESULTS_PATH = Path("data/routing_eval_results.csv")
DELAY_SECONDS = 4  # Keeps us under the Gemini free-tier rate limit.


def main() -> None:
    with EVAL_PATH.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    found_count = 0
    correct_count = 0
    results = []
    for i, row in enumerate(rows, start=1):
        expected = row["expected_department"].strip() or None
        error = ""
        try:
            chunks = retrieve_chunks(row["text"])
            decision = choose_department(row["text"], chunks)
            retrieved = [chunk.id for chunk in chunks]
            department = decision.department
        except (OpenAIError, ValidationError, ValueError) as exc:
            retrieved, department, error = [], None, type(exc).__name__

        found = row["expected_chunk"] in retrieved
        correct = department == expected and not error
        found_count += found
        correct_count += correct
        print(
            f"[{i:2}/{len(rows)}] id={row['id']:>2} "
            f"retrieval={'OK' if found else 'X'} department={'OK' if correct else 'X'} {error}"
        )
        results.append(
            {
                "id": row["id"],
                "text": row["text"],
                "expected_chunk": row["expected_chunk"],
                "retrieved_chunks": ";".join(retrieved),
                "chunk_found": found,
                "expected_department": expected or "",
                "actual_department": department or "",
                "department_correct": correct,
                "error": error,
            }
        )
        if i < len(rows):
            time.sleep(DELAY_SECONDS)

    total = len(rows)
    print(
        f"\nRetrieval: expected chunk in top {N_SEARCH_RESULTS}: "
        f"{found_count}/{total} ({found_count / total:.0%})"
    )
    print(f"Department correct: {correct_count}/{total} ({correct_count / total:.0%})")

    with RESULTS_PATH.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    print(f"\nDetailed results saved to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
