
"""
TicketPilot - Week 4 Evaluation Engine

Evaluates the real FastAPI triage endpoint against a ground-truth
dataset.

Metrics:
- Category accuracy
- Required tool coverage
- Forbidden tool violations
- Policy retrieval and citation correctness
- Escalation correctness
- Overall ticket pass rate

Ground-truth evaluation fields are kept local.
Only API-supported fields are sent to POST /triage.
"""

from __future__ import annotations

import argparse
import json
import sys
import time

from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_FILE = BASE_DIR / "eval_tickets.json"
REPORT_FILE = BASE_DIR / "evaluation_report.json"

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

# API rate limit: 10 requests per client per 60 seconds.
DEFAULT_DELAY_SECONDS = 6.5

DEFAULT_MAX_RETRIES = 2

VALID_CATEGORIES = {
    "billing",
    "shipping",
    "bug",
    "other",
}


# ============================================================
# 2. DATASET LOADING AND VALIDATION
# ============================================================

def load_dataset() -> list[dict[str, Any]]:
    """Load and validate the ground-truth dataset."""

    if not DATASET_FILE.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET_FILE}"
        )

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    if not isinstance(dataset, dict):
        raise ValueError(
            "Dataset root must be a JSON object."
        )

    tickets = dataset.get("tickets")

    if not isinstance(tickets, list) or len(tickets) < 10:
        raise ValueError(
            "At least 10 evaluation tickets are required."
        )

    ticket_ids = set()

    required_fields = {
        "ticket_id",
        "subject",
        "body",
        "customer_email",
        "order_id",
        "expected_category",
        "expected_policy_topic",
        "required_tools",
        "forbidden_tools",
        "expected_escalation",
    }

    for index, ticket in enumerate(tickets, start=1):

        if not isinstance(ticket, dict):
            raise ValueError(
                f"Ticket {index} must be a JSON object."
            )

        missing = required_fields - ticket.keys()

        if missing:
            raise ValueError(
                f"Ticket {index} is missing fields: "
                f"{sorted(missing)}"
            )

        ticket_id = ticket["ticket_id"]

        if not isinstance(ticket_id, str) or not ticket_id.strip():
            raise ValueError(
                f"Invalid ticket ID at position {index}."
            )

        if ticket_id in ticket_ids:
            raise ValueError(
                f"Duplicate ticket ID: {ticket_id}"
            )

        ticket_ids.add(ticket_id)

        for field in ("subject", "body"):
            if (
                not isinstance(ticket[field], str)
                or not ticket[field].strip()
            ):
                raise ValueError(
                    f"{field} must not be empty in {ticket_id}."
                )

        if ticket["expected_category"] not in VALID_CATEGORIES:
            raise ValueError(
                f"Invalid expected category in {ticket_id}."
            )

        for field in ("required_tools", "forbidden_tools"):
            if not isinstance(ticket[field], list):
                raise ValueError(
                    f"{field} must be a list in {ticket_id}."
                )

        if not isinstance(ticket["expected_escalation"], bool):
            raise ValueError(
                f"expected_escalation must be boolean in {ticket_id}."
            )

        if (
            ticket["expected_policy_topic"] is not None
            and not ticket.get("expected_policy_source")
        ):
            raise ValueError(
                f"Policy source is required in {ticket_id}."
            )

    return tickets


# ============================================================
# 3. BUILD API REQUEST PAYLOAD
# ============================================================

def build_api_payload(
    ticket: dict[str, Any],
) -> dict[str, Any]:
    """
    Extract only the five fields accepted by TicketPilot API.

    Ground-truth fields such as expected_category and required_tools
    must never be sent to the API.
    """

    return {
        "ticket_id": ticket["ticket_id"],
        "subject": ticket["subject"],
        "body": ticket["body"],
        "customer_email": ticket.get("customer_email", ""),
        "order_id": ticket.get("order_id"),
    }


# ============================================================
# 4. HTTP REQUEST HANDLING
# ============================================================

def send_request(
    url: str,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any], dict[str, str]]:
    """Send an HTTP GET or POST request."""

    if payload is None:

        request = Request(
            url,
            method="GET",
        )

    else:

        encoded_body = json.dumps(payload).encode("utf-8")

        request = Request(
            url,
            data=encoded_body,
            headers={
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
            method="POST",
        )

    try:

        with urlopen(request, timeout=180) as response:

            raw = response.read().decode("utf-8")

            data = json.loads(raw) if raw else {}

            return (
                response.status,
                data,
                dict(response.headers.items()),
            )

    except HTTPError as error:

        raw = error.read().decode(
            "utf-8",
            errors="replace",
        )

        try:
            data = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            data = {"error": raw}

        return (
            error.code,
            data,
            dict(error.headers.items()),
        )

    except (URLError, TimeoutError, OSError) as error:

        return (
            0,
            {
                "error": (
                    f"{type(error).__name__}: {error}"
                )
            },
            {},
        )


# ============================================================
# 5. POLICY CITATION VALIDATION
# ============================================================

def has_expected_policy_citation(
    citations: list[Any],
    expected_source: str | None,
) -> bool:
    """Check whether the expected policy document was cited."""

    if not expected_source:
        return False

    if not isinstance(citations, list):
        return False

    expected_filename = Path(
        expected_source.replace("\\", "/")
    ).name.lower()

    for citation in citations:

        if not isinstance(citation, dict):
            continue

        source = citation.get("source", "")

        if not isinstance(source, str):
            continue

        actual_filename = Path(
            source.replace("\\", "/")
        ).name.lower()

        if actual_filename == expected_filename:
            return True

    return False


# ============================================================
# 6. EVALUATE ONE TICKET
# ============================================================

def evaluate_ticket(
    ticket: dict[str, Any],
    result: dict[str, Any],
) -> dict[str, Any]:
    """Compare an API response with the ground-truth record."""

    # --------------------------------------------------------
    # Category correctness
    # --------------------------------------------------------

    expected_category = ticket["expected_category"]

    actual_category = result.get("category")

    category_correct = (
        actual_category == expected_category
    )

    # --------------------------------------------------------
    # Tool-call correctness
    # --------------------------------------------------------

    tools_used = result.get("tools_used", [])

    if not isinstance(tools_used, list):
        tools_used = []

    used_tools = set(tools_used)

    required_tools = set(ticket["required_tools"])

    # Escalation is also required when ground truth expects it.
    if ticket["expected_escalation"]:
        required_tools.add("escalate_to_human")

    forbidden_tools = set(ticket["forbidden_tools"])

    missing_tools = sorted(
        required_tools - used_tools
    )

    forbidden_violations = sorted(
        forbidden_tools & used_tools
    )

    tool_calls_correct = (
        not missing_tools
        and not forbidden_violations
    )

    # --------------------------------------------------------
    # Policy retrieval and citation correctness
    # --------------------------------------------------------

    expected_policy_topic = ticket["expected_policy_topic"]

    expected_source = ticket.get(
        "expected_policy_source"
    )

    policy_required = expected_policy_topic is not None

    policy_retrieval_attempted = bool(
        result.get(
            "policy_retrieval_attempted",
            False,
        )
    )

    citations = result.get(
        "policy_citations",
        [],
    )

    citation_source_correct = True
    citation_validation_passed = True

    if policy_required:

        citation_source_correct = has_expected_policy_citation(
            citations,
            expected_source,
        )

        citation_validation_passed = bool(
            result.get(
                "policy_citation_validation_passed",
                False,
            )
        )

        policy_correct = (
            policy_retrieval_attempted
            and citation_source_correct
            and citation_validation_passed
        )

    else:

        policy_correct = True

    # --------------------------------------------------------
    # Escalation correctness
    # --------------------------------------------------------

    expected_escalation = ticket["expected_escalation"]

    actual_escalation = (
        result.get("triage_outcome")
        == "escalated_for_review"
    )

    escalation_correct = (
        actual_escalation == expected_escalation
    )

    # --------------------------------------------------------
    # Overall ticket result
    # --------------------------------------------------------

    checks = {
        "category_correct": category_correct,
        "tool_calls_correct": tool_calls_correct,
        "policy_correct": policy_correct,
        "escalation_correct": escalation_correct,
    }

    passed = all(checks.values())

    return {
        "ticket_id": ticket["ticket_id"],
        "passed": passed,
        "checks": checks,
        "expected_category": expected_category,
        "actual_category": actual_category,
        "tools_used": sorted(used_tools),
        "missing_required_tools": missing_tools,
        "forbidden_tool_violations": forbidden_violations,
        "policy_topic": expected_policy_topic,
        "expected_policy_source": expected_source,
        "policy_retrieval_attempted": policy_retrieval_attempted,
        "expected_policy_source_cited": citation_source_correct,
        "policy_citation_validation_passed": citation_validation_passed,
        "expected_escalation": expected_escalation,
        "actual_escalation": actual_escalation,
        "confidence_score": result.get("confidence_score"),
        "triage_outcome": result.get("triage_outcome"),
        "draft_reply": result.get("draft_reply"),
        "api_result": result,
    }


# ============================================================
# 7. AGGREGATE METRICS
# ============================================================

def calculate_metrics(
    evaluations: list[dict[str, Any]],
) -> dict[str, Any]:
    """Calculate category accuracy and overall pass rates."""

    total = len(evaluations)

    if total == 0:
        return {
            "total_tickets": 0,
            "passed_tickets": 0,
            "failed_tickets": 0,
        }

    passed = sum(
        item["passed"]
        for item in evaluations
    )

    category_correct = sum(
        item["checks"]["category_correct"]
        for item in evaluations
    )

    tools_correct = sum(
        item["checks"]["tool_calls_correct"]
        for item in evaluations
    )

    escalation_correct = sum(
        item["checks"]["escalation_correct"]
        for item in evaluations
    )

    policy_evaluations = [
        item
        for item in evaluations
        if item.get("policy_topic") is not None
    ]

    policy_correct = sum(
        item["checks"]["policy_correct"]
        for item in policy_evaluations
    )

    def percentage(
        numerator: int,
        denominator: int,
    ) -> float:

        if denominator == 0:
            return 0.0

        return round(
            numerator / denominator * 100,
            2,
        )

    return {
        "total_tickets": total,
        "passed_tickets": passed,
        "failed_tickets": total - passed,
        "category_correct": category_correct,
        "category_accuracy_percent": percentage(
            category_correct,
            total,
        ),
        "tool_correct_tickets": tools_correct,
        "tool_correctness_percent": percentage(
            tools_correct,
            total,
        ),
        "policy_evaluated_tickets": len(policy_evaluations),
        "policy_correct_tickets": policy_correct,
        "policy_correctness_percent": percentage(
            policy_correct,
            len(policy_evaluations),
        ),
        "escalation_correct_tickets": escalation_correct,
        "escalation_accuracy_percent": percentage(
            escalation_correct,
            total,
        ),
        "overall_accuracy_percent": percentage(
            passed,
            total,
        ),
    }


# ============================================================
# 8. SAVE EVALUATION REPORT
# ============================================================

def save_report(
    report: dict[str, Any],
) -> None:
    """Save evaluation results as JSON."""

    with REPORT_FILE.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False,
        )


# ============================================================
# 9. MAIN EVALUATION RUNNER
# ============================================================

def run_evaluation(
    base_url: str,
    delay_seconds: float,
    max_retries: int,
    limit: int | None = None,
) -> int:
    """Run evaluation tickets against the live FastAPI endpoint."""

    tickets = load_dataset()

    if limit is not None:

        if limit < 1:
            raise ValueError(
                "--limit must be at least 1."
            )

        tickets = tickets[:limit]

    base_url = base_url.rstrip("/")

    health_url = f"{base_url}/health"
    triage_url = f"{base_url}/triage"

    print("=" * 72)
    print("TICKETPILOT WEEK 4 EVALUATION")
    print("=" * 72)

    print("Dataset:", DATASET_FILE.name)
    print("Tickets:", len(tickets))
    print("API endpoint:", triage_url)

    # --------------------------------------------------------
    # Check server health
    # --------------------------------------------------------

    status, health_data, _ = send_request(
        health_url
    )

    if status != 200:

        print("ERROR: API health check failed.")
        print("HTTP status:", status)
        print("Response:", health_data)

        return 1

    print("API health: PASSED")
    print("=" * 72)

    evaluations = []
    request_failures = 0

    # --------------------------------------------------------
    # Process evaluation tickets
    # --------------------------------------------------------

    for index, ticket in enumerate(tickets):

        if index > 0:

            print(
                f"\nWaiting {delay_seconds:.1f} seconds "
                "before the next API request..."
            )

            time.sleep(delay_seconds)

        print(
            f"\n[{index + 1}/{len(tickets)}] "
            f"Processing {ticket['ticket_id']}"
        )

        status = 0
        response_data: dict[str, Any] = {}
        response_headers: dict[str, str] = {}

        # IMPORTANT:
        # Keep ground-truth fields out of the API request.
        # This avoids HTTP 422 because TicketRequest forbids
        # additional fields.

        api_payload = build_api_payload(ticket)

        # ----------------------------------------------------
        # Send request, with bounded 429 retry handling
        # ----------------------------------------------------

        for attempt in range(max_retries + 1):

            status, response_data, response_headers = send_request(
                triage_url,
                api_payload,
            )

            if status == 200:
                break

            if status == 429 and attempt < max_retries:

                retry_after = response_headers.get(
                    "Retry-After",
                    "60",
                )

                try:
                    wait_seconds = max(
                        1.0,
                        float(retry_after),
                    )
                except (TypeError, ValueError):
                    wait_seconds = 60.0

                print(
                    "Rate limit reached. "
                    f"Retrying after {wait_seconds:.1f} seconds."
                )

                time.sleep(wait_seconds + 1.0)
                continue

            break

        # ----------------------------------------------------
        # Handle request failure
        # ----------------------------------------------------

        if status != 200 or not isinstance(response_data, dict):

            request_failures += 1

            print(
                f"REQUEST FAILED: HTTP {status}"
            )

            print("Response:", response_data)

            evaluations.append(
                {
                    "ticket_id": ticket["ticket_id"],
                    "passed": False,
                    "request_failed": True,
                    "http_status": status,
                    "error": response_data,
                    "checks": {
                        "category_correct": False,
                        "tool_calls_correct": False,
                        "policy_correct": False,
                        "escalation_correct": False,
                    },
                    "policy_topic": ticket["expected_policy_topic"],
                }
            )

            continue

        # ----------------------------------------------------
        # Evaluate successful response
        # ----------------------------------------------------

        evaluation = evaluate_ticket(
            ticket,
            response_data,
        )

        evaluations.append(evaluation)

        print(
            "Category:",
            "PASS" if evaluation["checks"]["category_correct"] else "FAIL",
            f"({evaluation['actual_category']} / "
            f"{evaluation['expected_category']})",
        )

        print(
            "Tool correctness:",
            "PASS" if evaluation["checks"]["tool_calls_correct"] else "FAIL",
        )

        if ticket["expected_policy_topic"] is not None:

            print(
                "Policy retrieval and citation:",
                "PASS" if evaluation["checks"]["policy_correct"] else "FAIL",
            )

        print(
            "Escalation:",
            "PASS" if evaluation["checks"]["escalation_correct"] else "FAIL",
        )

        print(
            "Ticket result:",
            "PASS" if evaluation["passed"] else "FAIL",
        )

    # ========================================================
    # 10. FINAL SUMMARY
    # ========================================================

    metrics = calculate_metrics(evaluations)

    report = {
        "dataset": DATASET_FILE.name,
        "api_endpoint": triage_url,
        "evaluation_mode": "live_api",
        "request_failures": request_failures,
        "metrics": metrics,
        "ticket_results": evaluations,
    }

    save_report(report)

    print("\n" + "=" * 72)
    print("FINAL EVALUATION SUMMARY")
    print("=" * 72)

    print("Total tickets:", metrics["total_tickets"])
    print("Passed:", metrics["passed_tickets"])
    print("Failed:", metrics["failed_tickets"])

    print(
        "Category accuracy:",
        f"{metrics['category_accuracy_percent']}%",
    )

    print(
        "Tool correctness:",
        f"{metrics['tool_correctness_percent']}%",
    )

    print(
        "Policy correctness:",
        f"{metrics['policy_correctness_percent']}%",
    )

    print(
        "Escalation accuracy:",
        f"{metrics['escalation_accuracy_percent']}%",
    )

    print(
        "Overall evaluation accuracy:",
        f"{metrics['overall_accuracy_percent']}%",
    )

    print(
        "\nReport saved to:",
        REPORT_FILE.name,
    )

    failed_tickets = [
        item["ticket_id"]
        for item in evaluations
        if not item["passed"]
    ]

    if failed_tickets:

        print("\nTickets requiring review:")

        for ticket_id in failed_tickets:
            print("-", ticket_id)

    else:
        print("\nAll evaluation tickets passed.")

    print("=" * 72)

    return (
        0
        if metrics["failed_tickets"] == 0
        else 1
    )


# ============================================================
# 11. COMMAND-LINE INTERFACE
# ============================================================

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the TicketPilot FastAPI triage endpoint."
        )
    )

    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="TicketPilot API base URL.",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=DEFAULT_DELAY_SECONDS,
        help="Seconds between API requests.",
    )

    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help="Maximum retries after HTTP 429.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Evaluate only the first N tickets.",
    )

    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate the dataset without making API calls.",
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative.")

    if args.max_retries < 0:
        parser.error("--max-retries cannot be negative.")

    try:

        tickets = load_dataset()

        if args.validate_only:

            print("Evaluation dataset validation: PASSED")
            print("Total tickets:", len(tickets))
            print("Unique ticket IDs:", len(tickets))
            print("API calls made: 0")

            return 0

        return run_evaluation(
            base_url=args.base_url,
            delay_seconds=args.delay,
            max_retries=args.max_retries,
            limit=args.limit,
        )

    except Exception as error:

        print(
            "Evaluation error:",
            f"{type(error).__name__}: {error}",
        )

        return 1


if __name__ == "__main__":
    sys.exit(main())
