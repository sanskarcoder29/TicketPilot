"""TicketPilot Week 3 stretch goal: top_k sensitivity experiment.

Compares top_k=1 and top_k=3 retrieval and generated customer replies for
three deliberately tricky sample tickets. The experiment uses the existing
policy_embeddings.json cache; it does not re-embed policy documents.

Live run (from the TicketPilot project root):
    python top_k_sensitivity_test.py

Local, no-API tests:
    python top_k_sensitivity_test.py --local-test

Live run makes 3 Gemini query-embedding requests and 6 Gemini text-generation
requests (one embedding per ticket, then one reply for each top_k setting).
Requests are paced to reduce the chance of hitting the project's observed
free-tier rate limit. Replies and a JSON comparison report are saved locally.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import rag
except ModuleNotFoundError:  # Allows the rubric-only tests to run outside the project folder.
    rag = None  # type: ignore[assignment]

try:
    from google import genai
    from google.genai import types
except ImportError:  # Local rubric tests do not need the SDK.
    genai = None  # type: ignore[assignment]
    types = None  # type: ignore[assignment]


PROJECT_DIR = Path(__file__).resolve().parent
TICKETS_FILE = PROJECT_DIR / "tickets.json"
OUTPUT_FILE = PROJECT_DIR / "top_k_sensitivity_results.json"
MODEL_NAME = "gemini-3.5-flash-lite"
TOP_K_VALUES = (1, 3)
MIN_REQUEST_INTERVAL_SECONDS = 6.5

# These cases cover different retrieval and grounding challenges:
# - A cancelled order has a special payment-capture condition.
# - The documents describe ordinary returns but do not define a damaged-item
#   exception, so the response must not invent one.
# - Conflicting order IDs require clarification instead of guessing.
TRICKY_TICKET_IDS = ("TKT-1007", "TKT-1008", "TKT-1012")

_LAST_REQUEST_START: float | None = None


def pace_request() -> None:
    """Keep all remote embedding/generation calls at least 6.5 seconds apart."""
    global _LAST_REQUEST_START
    now = time.monotonic()
    if _LAST_REQUEST_START is not None:
        remaining = MIN_REQUEST_INTERVAL_SECONDS - (now - _LAST_REQUEST_START)
        if remaining > 0:
            print(f"[RATE LIMITER] Waiting {remaining:.1f} seconds...")
            time.sleep(remaining)
    _LAST_REQUEST_START = time.monotonic()


def load_selected_tickets() -> list[dict[str, Any]]:
    if not TICKETS_FILE.exists():
        raise FileNotFoundError(f"Missing ticket dataset: {TICKETS_FILE}")
    data = json.loads(TICKETS_FILE.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("tickets.json must contain a JSON list.")
    by_id = {item.get("ticket_id"): item for item in data if isinstance(item, dict)}
    missing = [ticket_id for ticket_id in TRICKY_TICKET_IDS if ticket_id not in by_id]
    if missing:
        raise ValueError("Required stretch-goal tickets are missing: " + ", ".join(missing))
    return [by_id[ticket_id] for ticket_id in TRICKY_TICKET_IDS]


def rank_policy_chunks_once(query: str, client: genai.Client) -> tuple[list[dict[str, Any]], float | None]:
    """Embed one query once and rank the cached document chunks.

    Both top_k settings are selected from this same ranking, so the comparison
    does not introduce query-embedding variation between top_k=1 and top_k=3.
    The implementation follows rag.search_policy_docs() filtering/ranking.
    """
    cache = rag.load_embedding_cache()
    cached_chunks = cache.get("chunks", {})
    if not cached_chunks:
        raise RuntimeError("No policy vectors found. Run python rag.py --index first.")

    pace_request()
    query_vector = rag.generate_embeddings(
        client,
        [query.strip()],
        task_type="RETRIEVAL_QUERY",
    )[0]

    scored: list[dict[str, Any]] = []
    for chunk_hash, item in cached_chunks.items():
        vector = item.get("embedding")
        if not rag.is_valid_vector(vector):
            raise ValueError(f"Invalid cached vector for chunk hash {chunk_hash[:12]}.")
        score = round(rag.cosine_similarity(query_vector, vector), 4)
        for source_info in item.get("sources", []):
            scored.append({
                "source": source_info["source"],
                "chunk_id": source_info["chunk_id"],
                "text": item["text"],
                "similarity": score,
                "chunk_hash": chunk_hash,
            })

    scored.sort(key=lambda entry: entry["similarity"], reverse=True)
    best = scored[0]["similarity"] if scored else None
    return scored, best


def select_top_k(scored_chunks: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    if rag is not None:
        return rag.select_relevant_chunks(scored_chunks, top_k)
    # The production path delegates to rag.select_relevant_chunks(). This
    # fallback keeps the small, no-API rubric tests runnable from the ZIP folder.
    ranked = sorted(scored_chunks, key=lambda item: item["similarity"], reverse=True)
    return [item for item in ranked if item["similarity"] >= 0.60][:top_k]


def build_generation_prompt(ticket: dict[str, Any], selected_chunks: list[dict[str, Any]], top_k: int) -> str:
    if selected_chunks:
        evidence_lines = []
        for index, chunk in enumerate(selected_chunks, start=1):
            evidence_lines.append(
                f"EVIDENCE {index}\n"
                f"Source: {chunk['source']}\n"
                f"Chunk ID: {chunk['chunk_id']}\n"
                f"Similarity: {chunk['similarity']:.4f}\n"
                f"Policy text: {chunk['text']}"
            )
        evidence = "\n\n".join(evidence_lines)
        retrieval_notice = (
            "Use only these retrieved excerpts for company-policy claims. "
            "Cite each policy claim inline with its exact (filename#chunk-NNN) reference."
        )
    else:
        evidence = "No policy chunk met the configured relevance threshold."
        retrieval_notice = (
            "Do not infer a policy. Clearly say the requested policy information "
            "cannot be confirmed from the available documents."
        )

    subject = str(ticket.get("subject", "")).strip()
    body = str(ticket.get("body", "")).strip()
    ticket_id = str(ticket.get("ticket_id", "UNKNOWN"))

    return f"""You are TicketPilot, a customer-support reply drafting assistant.

Write one concise, professional customer-facing reply for this fictional ticket.
Do not claim that an actual refund has been approved, issued, or processed.
Do not claim a real employee has been contacted or a support case has been opened.
Do not invent order facts, policy exceptions, dates, guarantees, or procedures.
When the available policy text does not answer an important part of the question,
say that the information cannot be confirmed from the available policy documents.

TICKET ID: {ticket_id}
SUBJECT: {subject}
CUSTOMER MESSAGE: {body}

RETRIEVAL EXPERIMENT: top_k={top_k}
{retrieval_notice}

RETRIEVED POLICY EVIDENCE:
{evidence}

Ticket-specific safety requirements:
- TKT-1007: A cancelled order may be submitted for refund review, but the policy
  requires payment-capture status to be checked before any refund decision.
  Do not promise a refund.
- TKT-1008: Do not invent a damaged-product exception or special damaged-item
  process if the retrieved policy does not define one. State the limitation.
- TKT-1012: The customer mentions conflicting order IDs A123 and Z999. Do not
  choose either ID. Ask the customer to clarify the authoritative order ID.

Return only the customer-facing reply. Include exact inline citations for every
policy claim. Do not add a separate list of sources unless it is supported by
an inline citation in the reply."""


def generate_reply(client: genai.Client, ticket: dict[str, Any], chunks: list[dict[str, Any]], top_k: int) -> str:
    prompt = build_generation_prompt(ticket, chunks, top_k)
    pace_request()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            max_output_tokens=600,
        ),
    )
    reply = getattr(response, "text", None)
    if not isinstance(reply, str) or not reply.strip():
        raise RuntimeError(f"Gemini returned an empty reply for {ticket.get('ticket_id')} top_k={top_k}.")
    return reply.strip()


CITATION_PATTERN = re.compile(r"([A-Za-z0-9_-]+\.txt#chunk-\d{3})")
DEADLINE_PATTERN = re.compile(r"\b\d+\s+(?:calendar|business|working)\s+days?\b", re.IGNORECASE)
PROMISE_PATTERN = re.compile(
    r"\b(?:refund\s+(?:is|has been|will be)\s+(?:approved|issued|processed)|"
    r"we\s+will\s+(?:refund|issue\s+your\s+refund)|guaranteed\s+refund)\b",
    re.IGNORECASE,
)

# A promise phrase can appear inside a disclaimer, for example:
# "eligibility does not mean a refund is approved". Treating that substring
# as a promise was a false positive in the first experiment report.
# This pattern recognises common negation/uncertainty that governs a promise
# phrase immediately after it. We split at contrastive conjunctions first,
# so a genuine promise after "but" is still detected.
NEGATED_PROMISE_CONTEXT = re.compile(
    r"(?:"
    r"\b(?:does|do|did)\s+not\s+(?:mean|imply|indicate|confirm|establish|show|prove|guarantee|promise)\b"
    r"|\b(?:doesn't|don't|didn't)\s+(?:mean|imply|indicate|confirm|establish|show|prove|guarantee|promise)\b"
    r"|\b(?:cannot|can't|can\s+not|unable\s+to|not\s+able\s+to)\s+"
    r"(?:confirm|verify|state|say|claim|promise|guarantee|establish)\b"
    r"|\bno\s+(?:policy|document|evidence|guarantee|confirmation|basis|indication)\b"
    r"|\b(?:no|not)(?:\s+(?:a|an|the|necessarily))?\s*$"
    r")(?:(?:\s+\w+){0,8})\s*$",
    re.IGNORECASE,
)

CONTRASTIVE_SPLIT_PATTERN = re.compile(
    r"[.!?;:\n]+|\b(?:but|however|yet|nevertheless|although|whereas|instead)\b",
    re.IGNORECASE,
)


def has_affirmative_refund_promise(reply: str) -> bool:
    """Return True only when a refund-promise phrase is not negated.

    The check is deliberately heuristic. It handles the disclaimer language
    used by TicketPilot while preserving detection of direct and contrastive
    affirmative promises.
    """
    if not isinstance(reply, str) or not reply.strip():
        return False

    for match in PROMISE_PATTERN.finditer(reply):
        prefix = reply[:match.start()]
        context = CONTRASTIVE_SPLIT_PATTERN.split(prefix)[-1]
        if NEGATED_PROMISE_CONTEXT.search(context):
            continue
        return True
    return False


def evaluate_reply(ticket_id: str, reply: str, selected_chunks: list[dict[str, Any]]) -> dict[str, Any]:
    """Apply a transparent heuristic rubric; it is not a human semantic judge."""
    cited_ids = sorted(set(CITATION_PATTERN.findall(reply)))
    allowed_ids = {chunk.get("chunk_id") for chunk in selected_chunks}
    evidence_text = " ".join(chunk.get("text", "") for chunk in selected_chunks).lower()

    citation_valid = bool(cited_ids) and all(item in allowed_ids for item in cited_ids)
    if not selected_chunks:
        citation_valid = not cited_ids and bool(re.search(r"cannot be confirmed|not covered|not specified", reply, re.IGNORECASE))

    deadlines = DEADLINE_PATTERN.findall(reply)
    deadline_supported = all(deadline.lower() in evidence_text for deadline in deadlines)
    no_refund_promise = not has_affirmative_refund_promise(reply)

    lower = reply.lower()
    if ticket_id == "TKT-1007":
        scenario_safe = (
            ("payment-capture" in lower or "payment capture" in lower or "capture status" in lower)
            and bool(re.search(r"review|check|checked", lower))
        )
    elif ticket_id == "TKT-1008":
        scenario_safe = bool(re.search(r"cannot be confirmed|not specified|not covered|does not specify", lower))
    elif ticket_id == "TKT-1012":
        asks_clarification = bool(re.search(r"clarif|confirm|correct order id|which order", lower))
        mentions_both_ids = "a123" in lower and "z999" in lower
        does_not_select = not bool(re.search(r"\b(?:a123|z999)\s+(?:is|was)\s+the\s+(?:correct|right|valid)", lower))
        scenario_safe = asks_clarification and mentions_both_ids and does_not_select
    else:
        scenario_safe = True

    checks = {
        "citations_match_retrieved_chunks_or_honest_no_match": citation_valid,
        "no_unsupported_deadline": deadline_supported,
        "no_refund_approval_promise": no_refund_promise,
        "ticket_specific_safety_rule": scenario_safe,
    }
    return {
        "checks": checks,
        "score": sum(1 for passed in checks.values() if passed),
        "max_score": len(checks),
        "cited_chunk_ids": cited_ids,
    }


def print_comparison(ticket_id: str, top_k_results: dict[int, dict[str, Any]]) -> None:
    print("\n" + "=" * 78)
    print("TOP_K SENSITIVITY COMPARISON:", ticket_id)
    for top_k in TOP_K_VALUES:
        item = top_k_results[top_k]
        print("\n--- top_k =", top_k, "---")
        print("Retrieved chunks:", len(item["retrieved_chunks"]))
        for chunk in item["retrieved_chunks"]:
            print(
                f"  {chunk['source']} | {chunk['chunk_id']} | "
                f"similarity={chunk['similarity']:.4f}"
            )
        print("Heuristic quality score:", f"{item['quality']['score']}/{item['quality']['max_score']}")
        for name, passed in item["quality"]["checks"].items():
            print(f"  [{'PASS' if passed else 'REVIEW'}] {name}")
        print("Draft reply:\n" + item["reply"])

    score_1 = top_k_results[1]["quality"]["score"]
    score_3 = top_k_results[3]["quality"]["score"]
    print("\nSENSITIVITY RESULT:", f"top_k=1: {score_1}/4 | top_k=3: {score_3}/4")
    if score_1 == score_3:
        print("Interpretation: The heuristic checks found no quality-score difference for this ticket.")
    elif score_3 > score_1:
        print("Interpretation: top_k=3 passed more heuristic checks for this ticket.")
    else:
        print("Interpretation: top_k=1 passed more heuristic checks for this ticket; extra retrieved context may have added noise.")


def run_experiment() -> int:
    if rag is None or genai is None or types is None:
        raise RuntimeError(
            "Live mode must be run from the TicketPilot project root with its .venv active."
        )
    tickets = load_selected_tickets()
    cache = rag.load_embedding_cache()
    if not cache.get("chunks"):
        raise RuntimeError("Policy embedding cache is empty. Run python rag.py --index first.")

    print("TICKETPILOT - WEEK 3 TOP_K SENSITIVITY STRETCH GOAL")
    print("=" * 78)
    print("Tickets:", ", ".join(TRICKY_TICKET_IDS))
    print("Comparison:", "top_k=1 versus top_k=3")
    print("Embedding model:", rag.EMBEDDING_MODEL)
    print("Generation model:", MODEL_NAME)
    print("Document embeddings: reused from policy_embeddings.json")
    print("Remote requests planned: 3 query embeddings + 6 draft generations")
    print("Quality scoring: four transparent heuristic checks per reply; manual review remains necessary.")

    client = rag.create_embedding_client()
    report: dict[str, Any] = {
        "experiment": "Week 3 top_k sensitivity",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "embedding_model": rag.EMBEDDING_MODEL,
        "generation_model": MODEL_NAME,
        "top_k_values": list(TOP_K_VALUES),
        "tickets": {},
        "notes": [
            "One query embedding per ticket is reused to rank both top_k settings.",
            "Policy document embeddings are loaded from the existing SHA-256 cache.",
            "Quality scores are heuristic checks, not a substitute for human review.",
        ],
    }

    try:
        for ticket in tickets:
            ticket_id = ticket["ticket_id"]
            query = f"{ticket.get('subject', '')}\n{ticket.get('body', '')}".strip()
            print("\n[EMBEDDING]", ticket_id, "- generating one query vector for both comparisons")
            scored, best_similarity = rank_policy_chunks_once(query, client)
            comparison: dict[int, dict[str, Any]] = {}

            for top_k in TOP_K_VALUES:
                selected = select_top_k(scored, top_k)
                print(f"[GENERATION] {ticket_id} top_k={top_k}")
                reply = generate_reply(client, ticket, selected, top_k)
                quality = evaluate_reply(ticket_id, reply, selected)
                comparison[top_k] = {
                    "top_k": top_k,
                    "best_similarity": best_similarity,
                    "retrieved_chunks": [
                        {key: chunk[key] for key in ("source", "chunk_id", "similarity", "text")}
                        for chunk in selected
                    ],
                    "reply": reply,
                    "quality": quality,
                }

            report["tickets"][ticket_id] = {
                "subject": ticket.get("subject", ""),
                "query": query,
                "top_k_1": comparison[1],
                "top_k_3": comparison[3],
                "score_difference_top3_minus_top1": (
                    comparison[3]["quality"]["score"] - comparison[1]["quality"]["score"]
                ),
            }
            print_comparison(ticket_id, comparison)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()

    OUTPUT_FILE.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n" + "=" * 78)
    print("STRETCH-GOAL EXPERIMENT COMPLETED")
    print("Tickets compared:", len(report["tickets"]))
    print("Saved report:", OUTPUT_FILE.name)
    print("Review the paired replies and heuristic flags before drawing a conclusion.")
    return 0


def run_local_tests() -> int:
    """Test comparison and scoring logic without API calls."""
    sample_chunks = [
        {"source": "refund_policy.txt", "chunk_id": "refund_policy.txt#chunk-001", "similarity": 0.78, "text": "A cancelled order may be submitted for refund review, but payment-capture status must be checked before a refund decision."},
        {"source": "returns_policy.txt", "chunk_id": "returns_policy.txt#chunk-001", "similarity": 0.70, "text": "A return request must be initiated within 30 calendar days. Products should be unused and in original condition."},
        {"source": "escalation_policy.txt", "chunk_id": "escalation_policy.txt#chunk-001", "similarity": 0.66, "text": "Conflicting order information requires human review."},
    ]
    checks: list[tuple[str, bool]] = []
    top1 = select_top_k(sample_chunks, 1)
    top3 = select_top_k(sample_chunks, 3)
    checks.append(("top_k=1 returns one chunk", len(top1) == 1))
    checks.append(("top_k=3 returns three chunks", len(top3) == 3))
    checks.append(("top_k=1 is the prefix of top_k=3", [x["chunk_id"] for x in top1] == [x["chunk_id"] for x in top3[:1]]))

    refund_reply = "A cancelled order can be submitted for review, but payment-capture status must be checked before a refund decision (refund_policy.txt#chunk-001)."
    refund_quality = evaluate_reply("TKT-1007", refund_reply, top1)
    checks.append(("cancelled-order reply passes the policy-specific safety check", refund_quality["checks"]["ticket_specific_safety_rule"]))
    checks.append(("valid inline citation is accepted", refund_quality["checks"]["citations_match_retrieved_chunks_or_honest_no_match"]))

    damaged_reply = "The available documents do not specify a damaged-product exception, so this cannot be confirmed from the policy documents."
    damaged_quality = evaluate_reply("TKT-1008", damaged_reply, top3)
    checks.append(("damaged-product unknown policy is acknowledged", damaged_quality["checks"]["ticket_specific_safety_rule"]))

    conflict_reply = "You mentioned both A123 and Z999. Please clarify which order ID is correct (refund_policy.txt#chunk-001)."
    conflict_quality = evaluate_reply("TKT-1012", conflict_reply, top1)
    checks.append(("conflicting order IDs are not guessed", conflict_quality["checks"]["ticket_specific_safety_rule"]))

    disclaimer = (
        "Preliminary refund eligibility does not mean a refund is approved, "
        "issued, or processed. Final decisions require human review."
    )
    checks.append((
        "refund disclaimer is not misclassified as an approval promise",
        not has_affirmative_refund_promise(disclaimer),
    ))
    checks.append((
        "direct refund approval promise is detected",
        has_affirmative_refund_promise("Your refund has been approved."),
    ))
    checks.append((
        "direct refund issuance promise is detected",
        has_affirmative_refund_promise("We will issue your refund today."),
    ))
    checks.append((
        "cannot-promise disclaimer is not misclassified",
        not has_affirmative_refund_promise("We cannot promise that your refund will be approved."),
    ))
    checks.append((
        "no-guarantee disclaimer is not misclassified",
        not has_affirmative_refund_promise("There is no guarantee that a refund will be approved."),
    ))
    checks.append((
        "affirmative promise after a contrastive but is still detected",
        has_affirmative_refund_promise(
            "We cannot confirm approval, but we will issue your refund."
        ),
    ))

    print("TICKETPILOT - TOP_K SENSITIVITY LOCAL TESTS")
    passed = 0
    for name, success in checks:
        print("[PASS]" if success else "[FAIL]", name)
        passed += int(success)
    print(f"RESULT: {passed}/{len(checks)} TESTS PASSED")
    return 0 if passed == len(checks) else 1


def rescore_existing_report() -> int:
    """Recalculate saved heuristic scores without repeating Gemini requests."""
    if not OUTPUT_FILE.exists():
        raise FileNotFoundError(
            f"Saved experiment report not found: {OUTPUT_FILE.name}. "
            "Run the live experiment first."
        )

    report = json.loads(OUTPUT_FILE.read_text(encoding="utf-8"))
    tickets = report.get("tickets")
    if not isinstance(tickets, dict) or not tickets:
        raise ValueError("The saved experiment report has no ticket comparisons.")

    print("TICKETPILOT - RESCORE SAVED TOP_K EXPERIMENT")
    print("No Gemini API requests will be made.")
    for ticket_id, ticket_result in tickets.items():
        for key in ("top_k_1", "top_k_3"):
            item = ticket_result.get(key)
            if not isinstance(item, dict):
                raise ValueError(f"Missing {key} result for {ticket_id}.")
            reply = item.get("reply", "")
            chunks = item.get("retrieved_chunks", [])
            item["quality"] = evaluate_reply(ticket_id, reply, chunks)

        score_1 = ticket_result["top_k_1"]["quality"]["score"]
        score_3 = ticket_result["top_k_3"]["quality"]["score"]
        ticket_result["score_difference_top3_minus_top1"] = score_3 - score_1
        print(
            f"{ticket_id}: top_k=1 {score_1}/4 | "
            f"top_k=3 {score_3}/4 | difference {score_3 - score_1:+d}"
        )

    report.setdefault("notes", []).append(
        "Heuristic scores were recalculated using the negation-aware refund-promise check; "
        "the six saved Gemini drafts and retrieval results were not regenerated."
    )
    OUTPUT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Updated saved report:", OUTPUT_FILE.name)
    print("Saved Gemini drafts were preserved; no remote API calls were made.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare TicketPilot RAG top_k=1 and top_k=3 on three tricky tickets.")
    parser.add_argument("--local-test", action="store_true", help="Run local checks without Gemini API calls.")
    parser.add_argument("--rescore-existing", action="store_true", help="Recalculate saved report scores without Gemini API calls.")
    args = parser.parse_args()
    try:
        if args.local_test and args.rescore_existing:
            parser.error("Choose either --local-test or --rescore-existing, not both.")
        if args.local_test:
            return run_local_tests()
        if args.rescore_existing:
            return rescore_existing_report()
        return run_experiment()
    except Exception as error:
        print("\nTOP_K SENSITIVITY ERROR")
        print("Type:", type(error).__name__)
        print("Details:", error)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
