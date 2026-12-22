
"""
TicketPilot - Week 4 FastAPI Application

Features:
- POST /triage
- POST /triage/batch
- GET /health
- Pydantic input validation
- Existing Week 3 Gemini agent integration
- All five existing application tools retained through agent.py
- Weighted primary-intent confidence heuristic
- Negation-aware classification
- Existing escalation preservation
- No duplicate escalation records
- Policy-retrieval guardrails
- Per-client rate limiting
- Persistent UTC request logging
- Batch processing with per-ticket and total latency
- Safe individual batch failure handling
"""

from __future__ import annotations

import logging
import math
import re
import threading
import time

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
)

import agent as ticket_agent


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

LOG_DIR = BASE_DIR / "logs"
LOG_FILE = LOG_DIR / "triage_api.log"

LOG_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger("ticketpilot.api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not any(
    handler.get_name() == "ticketpilot_file"
    for handler in logger.handlers
):
    file_handler = logging.FileHandler(
        LOG_FILE,
        encoding="utf-8",
    )

    file_handler.set_name("ticketpilot_file")

    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s"
    )

    formatter.converter = time.gmtime

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)


app = FastAPI(
    title="TicketPilot API",
    description=(
        "API for the AI-powered support ticket triage agent. "
        "Supports individual and batch ticket processing."
    ),
    version="4.1.0",
)


# ============================================================
# 2. GEMINI CLIENT MANAGEMENT
# ============================================================

_gemini_client = None
_client_lock = threading.Lock()


def get_gemini_client():
    """Create the Gemini client once and reuse it."""

    global _gemini_client

    if _gemini_client is None:
        with _client_lock:
            if _gemini_client is None:
                _gemini_client = ticket_agent.create_client()

    return _gemini_client


# ============================================================
# 3. BASIC RATE LIMITING
# ============================================================

RATE_LIMIT_REQUESTS = 10
RATE_LIMIT_WINDOW_SECONDS = 60

_rate_limit_lock = threading.Lock()

# Client IP -> (window start, request count)
_rate_limit_state: dict[str, tuple[float, int]] = {}


def enforce_rate_limit(client_host: str) -> None:
    """
    Allow ten HTTP requests per client in a 60-second window.

    A batch request counts as one HTTP request.
    Each Gemini model request is separately paced by agent.py.

    This is an in-memory, single-process demonstration guardrail.
    """

    now = time.monotonic()

    with _rate_limit_lock:

        if len(_rate_limit_state) > 1000:

            expired = [
                host
                for host, (started, _) in _rate_limit_state.items()
                if now - started >= RATE_LIMIT_WINDOW_SECONDS
            ]

            for host in expired:
                _rate_limit_state.pop(host, None)

        bucket = _rate_limit_state.get(client_host)

        if bucket is None:
            _rate_limit_state[client_host] = (now, 1)
            return

        window_started, request_count = bucket

        if now - window_started >= RATE_LIMIT_WINDOW_SECONDS:
            _rate_limit_state[client_host] = (now, 1)
            return

        if request_count >= RATE_LIMIT_REQUESTS:

            retry_after = max(
                1,
                math.ceil(
                    RATE_LIMIT_WINDOW_SECONDS
                    - (now - window_started)
                ),
            )

            raise HTTPException(
                status_code=429,
                detail=(
                    "Rate limit exceeded. Please retry "
                    "after the indicated interval."
                ),
                headers={
                    "Retry-After": str(retry_after)
                },
            )

        _rate_limit_state[client_host] = (
            window_started,
            request_count + 1,
        )


# ============================================================
# 4. CONFIDENCE HEURISTIC
# ============================================================

CATEGORY_PATTERNS = {
    "billing": (
        (r"\brefunds?\b", 3.0),
        (r"\bmoney\s+back\b", 3.0),
        (r"\breimbursement\b", 3.0),
        (r"\bbilling\b", 3.0),
        (r"\bpayments?\b", 3.0),
        (r"\bpaid\b", 2.0),
        (r"\bcharged?\b", 3.0),
        (r"\bcharges?\b", 2.5),
        (r"\bdeducted\b", 2.5),
        (r"\btransactions?\b", 2.5),
        (r"\binvoice\b", 2.5),
        (r"\bovercharged\b", 3.0),
        (
            r"\bduplicate\s+(?:charge|payment|transaction)\b",
            3.0,
        ),
        (
            r"\bcharged\s+(?:twice|two\s+times)\b",
            3.0,
        ),
        (
            r"\bpayment\s+(?:failed|failure|dispute)\b",
            3.0,
        ),
    ),

    "bug": (
        (r"\bcrash(?:es|ed|ing)?\b", 2.5),
        (r"\berrors?\b", 2.5),
        (r"\bbugs?\b", 2.5),
        (r"\blog\s*in\b", 2.5),
        (r"\bpassword\b", 1.5),
        (r"\breset\s+link\b", 2.5),
        (r"\bcannot\s+access\b", 2.5),
        (r"\bcan['’]?t\s+access\b", 2.5),
        (r"\bunable\s+to\s+access\b", 2.5),
        (r"\bapplication\b", 1.5),
        (r"\bapp\b", 1.5),
        (r"\bnot\s+working\b", 2.5),
        (r"\bdoesn['’]?t\s+work\b", 2.5),
        (r"\btechnical\b", 2.0),
        (r"\bsoftware\b", 2.0),
    ),

    "shipping": (
        (r"\bshipping\b", 2.5),
        (r"\bshipment\b", 2.5),
        (r"\bdelivery\b", 2.5),
        (r"\bdelivered\b", 0.5),
        (r"\bshipped\b", 0.5),
        (r"\btracking\b", 2.5),
        (r"\bpackage\b", 1.5),
        (r"\bparcel\b", 1.5),
        (r"\bcourier\b", 1.5),
        (r"\bdelayed?\b", 2.5),
        (r"\baddress\b", 1.0),
        (r"\bdamaged\b", 1.5),
        (r"\bbroken\b", 1.5),
        (r"\bmissing\s+package\b", 2.5),
    ),
}

CONFIDENCE_THRESHOLD = 0.60

NEGATION_PATTERN = re.compile(
    r"\b(?:"
    r"do\s+not|don't|does\s+not|doesn't|"
    r"did\s+not|didn't|cannot|can't|"
    r"no|not|never|without|neither|nor"
    r")\b(?:[\W_]+\w+){0,6}[\W_]*$",
    re.IGNORECASE,
)


def _is_negated_match(
    text: str,
    match_start: int,
) -> bool:
    """Check whether a keyword occurrence is negated."""

    boundaries = [
        text.rfind(".", 0, match_start),
        text.rfind("!", 0, match_start),
        text.rfind("?", 0, match_start),
        text.rfind(";", 0, match_start),
        text.rfind("\n", 0, match_start),
    ]

    sentence_start = max(boundaries) + 1

    prefix = text[sentence_start:match_start]

    return bool(
        NEGATION_PATTERN.search(prefix)
    )


def estimate_category_confidence(
    ticket: dict[str, Any],
    actual_category: str,
) -> tuple[float, str]:
    """
    Estimate category confidence through weighted evidence.

    Classification itself uses the existing Week 3 classifier.

    The returned score is a heuristic, not a calibrated probability.
    """

    text = (
        f"{ticket.get('subject', '')} "
        f"{ticket.get('body', '')}"
    )

    scores: dict[str, float] = {}

    for category, patterns in CATEGORY_PATTERNS.items():

        score = 0.0

        for pattern, weight in patterns:

            for match in re.finditer(
                pattern,
                text,
                flags=re.IGNORECASE,
            ):

                if not _is_negated_match(
                    text,
                    match.start(),
                ):
                    score += weight

        scores[category] = score

    expected_category = (
        ticket_agent.classify_ticket_category(text)
    )

    if expected_category == "other":
        return 0.35, expected_category

    expected_score = scores.get(
        expected_category,
        0.0,
    )

    competitors = [
        score
        for category, score in scores.items()
        if category != expected_category
    ]

    strongest_competitor = max(
        competitors,
        default=0.0,
    )

    margin = expected_score - strongest_competitor

    if expected_score == 0:
        confidence = 0.35

    elif margin < 0:
        confidence = 0.40

    elif expected_score >= 2.5 and margin >= 1.5:
        confidence = 0.85

    elif expected_score >= 1.5 and margin >= 0.75:
        confidence = 0.70

    else:
        confidence = 0.55

    if actual_category != expected_category:
        confidence = min(confidence, 0.40)

    return round(confidence, 2), expected_category


# ============================================================
# 5. REQUEST VALIDATION
# ============================================================

class TicketRequest(BaseModel):
    """Validate one incoming support ticket."""

    model_config = ConfigDict(extra="forbid")

    ticket_id: str = Field(
        min_length=1,
        max_length=100,
    )

    subject: str = Field(
        min_length=1,
        max_length=500,
    )

    body: str = Field(
        min_length=1,
        max_length=10000,
    )

    customer_email: str = Field(
        default="",
        max_length=254,
    )

    order_id: str | None = Field(
        default=None,
        max_length=100,
    )

    @field_validator("ticket_id", "subject", "body")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:

        cleaned = value.strip()

        if not cleaned:
            raise ValueError(
                "This field cannot be empty."
            )

        return cleaned

    @field_validator("customer_email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        return value.strip()

    @field_validator("order_id")
    @classmethod
    def clean_order_id(
        cls,
        value: str | None,
    ) -> str | None:

        if value is None:
            return None

        cleaned = value.strip()

        return cleaned or None


# ============================================================
# 6. BATCH REQUEST VALIDATION
# ============================================================

class BatchTicketRequest(BaseModel):
    """
    Accept between one and ten tickets per batch.

    Duplicate ticket IDs within one batch are rejected.
    """

    model_config = ConfigDict(extra="forbid")

    tickets: list[TicketRequest] = Field(
        min_length=1,
        max_length=10,
    )

    @field_validator("tickets")
    @classmethod
    def validate_unique_ticket_ids(
        cls,
        tickets: list[TicketRequest],
    ) -> list[TicketRequest]:

        ticket_ids = [
            ticket.ticket_id
            for ticket in tickets
        ]

        if len(ticket_ids) != len(set(ticket_ids)):

            raise ValueError(
                "Ticket IDs must be unique within a batch."
            )

        return tickets


# ============================================================
# 7. API RESPONSE MODELS
# ============================================================

class TriageResponse(BaseModel):
    """Structured single-ticket response."""

    ticket_id: str
    category: str
    draft_reply: str

    tools_used: list[str]
    blocked_tool_requests: list[str]

    human_escalations: list[dict[str, Any]]

    policy_retrieval_required: bool
    policy_retrieval_attempted: bool
    policy_citations: list[dict[str, Any]]
    policy_citation_validation_passed: bool

    safety_cap_reached: bool
    category_fallback_used: bool

    confidence_score: float
    confidence_method: str
    triage_outcome: str


class BatchTicketResult(BaseModel):
    """Result and timing information for one batch ticket."""

    ticket_id: str

    status: str

    latency_ms: float

    result: TriageResponse | None = None

    error: str | None = None


class BatchTriageResponse(BaseModel):
    """Summary returned by the batch endpoint."""

    total_tickets: int

    succeeded: int

    failed: int

    total_latency_ms: float

    results: list[BatchTicketResult]


# ============================================================
# 8. RESPONSE NORMALIZATION
# ============================================================

def safe_string_list(value: Any) -> list[str]:
    """Keep only string entries."""

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, str)
    ]


def safe_dict_list(value: Any) -> list[dict[str, Any]]:
    """Keep only dictionary entries."""

    if not isinstance(value, list):
        return []

    return [
        item
        for item in value
        if isinstance(item, dict)
    ]


# ============================================================
# 9. ESCALATION AND POLICY GUARDRAILS
# ============================================================

def apply_escalation_guardrails(
    ticket: dict[str, Any],
    result: dict[str, Any],
    confidence: float,
    expected_category: str,
) -> None:
    """
    Apply confidence and policy-retrieval guardrails.

    Existing Week 3 escalation records are preserved.
    Duplicate escalation records are not created.
    """

    tools_used = result.setdefault(
        "tools_called",
        [],
    )

    escalations = result.setdefault(
        "human_escalations",
        [],
    )

    if not isinstance(tools_used, list):
        tools_used = []
        result["tools_called"] = tools_used

    if not isinstance(escalations, list):
        escalations = []
        result["human_escalations"] = escalations

    # An existing Week 3 escalation is authoritative.
    if escalations:

        if "escalate_to_human" not in tools_used:
            tools_used.append("escalate_to_human")

        result["triage_outcome"] = "escalated_for_review"

        logger.info(
            "Existing escalation recognized | ticket_id=%s | "
            "records=%s",
            ticket["ticket_id"],
            len(escalations),
        )

        return

    # Tool call without a successful escalation record.
    if "escalate_to_human" in tools_used:

        result["triage_outcome"] = "escalation_record_failed"

        result["draft_reply"] = (
            "This ticket requires human review, but a successful "
            "simulated review record could not be verified. "
            "Please route the ticket for manual review. "
            "No real support representative has been contacted."
        )

        logger.error(
            "Escalation record missing | ticket_id=%s",
            ticket["ticket_id"],
        )

        return

    reasons: list[str] = []

    if confidence < CONFIDENCE_THRESHOLD:

        reasons.append(
            f"Low category confidence: {confidence:.2f}. "
            f"Expected category: {expected_category}."
        )

    policy_required = (
        bool(result.get("policy_retrieval_required", False))
        or ticket_agent.requires_policy_retrieval(ticket)
    )

    policy_attempted = bool(
        result.get("policy_retrieval_attempted", False)
    )

    if (
        policy_required
        and (
            "search_policy_docs" not in tools_used
            or not policy_attempted
        )
    ):

        reasons.append(
            "Required policy retrieval was not completed."
        )

    if not reasons:

        result["triage_outcome"] = "processed"
        return

    combined_reason = " ".join(reasons)

    try:

        escalation_result = ticket_agent.execute_tool(
            "escalate_to_human",
            {
                "reason": combined_reason,
            },
        )

    except Exception as exc:

        logger.error(
            "Escalation tool failed | ticket_id=%s | "
            "error_type=%s",
            ticket["ticket_id"],
            type(exc).__name__,
        )

        escalation_result = {
            "escalated": False,
        }

    if (
        not isinstance(escalation_result, dict)
        or not escalation_result.get("escalated")
    ):

        result["triage_outcome"] = "escalation_record_failed"

        result["draft_reply"] = (
            "This ticket could not be safely resolved. "
            "The simulated human-review record could not be "
            "created. Please route this ticket for manual review."
        )

        return

    escalations.append(
        {
            "ticket_id": ticket["ticket_id"],
            **escalation_result,
        }
    )

    tools_used.append("escalate_to_human")

    result["triage_outcome"] = "escalated_for_review"

    result["escalation_reasons"] = reasons

    result["draft_reply"] = (
        "This request requires additional human review because "
        + combined_reason
        + " A simulated human-review record has been created. "
        "No real support representative has been contacted."
    )


# ============================================================
# 10. SHARED TICKET PROCESSING PIPELINE
# ============================================================

def process_ticket_data(
    ticket_data: dict[str, Any],
) -> TriageResponse:
    """
    Process one ticket through the same Week 3 agent.

    Both POST /triage and POST /triage/batch call this function.
    """

    ticket_id = ticket_data["ticket_id"]

    received_at = datetime.now(
        timezone.utc
    ).isoformat()

    logger.info(
        "Request received | ticket_id=%s | timestamp=%s",
        ticket_id,
        received_at,
    )

    # --------------------------------------------------------
    # Initialize Gemini client
    # --------------------------------------------------------

    try:

        client = get_gemini_client()

    except Exception as exc:

        logger.error(
            "Gemini client initialization failed | "
            "ticket_id=%s | error_type=%s",
            ticket_id,
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=503,
            detail=(
                "TicketPilot cannot currently initialize "
                "the AI service."
            ),
        ) from exc

    # --------------------------------------------------------
    # Run the existing Week 3 agent
    # --------------------------------------------------------

    try:

        result = ticket_agent.run_ticket(
            ticket_data,
            client,
            request_fn=ticket_agent.generate_content_with_retry,
        )

    except Exception as exc:

        logger.exception(
            "Ticket processing failed | ticket_id=%s",
            ticket_id,
        )

        raise HTTPException(
            status_code=502,
            detail=(
                "Ticket processing could not be completed. "
                "Please retry or request human review."
            ),
        ) from exc

    if not isinstance(result, dict):

        logger.error(
            "Invalid agent response | ticket_id=%s",
            ticket_id,
        )

        raise HTTPException(
            status_code=502,
            detail="The agent returned an invalid result.",
        )

    # --------------------------------------------------------
    # Estimate category confidence
    # --------------------------------------------------------

    actual_category = result.get(
        "category",
        "unprocessed",
    )

    confidence, expected_category = (
        estimate_category_confidence(
            ticket_data,
            actual_category,
        )
    )

    # --------------------------------------------------------
    # Apply Week 4 guardrails
    # --------------------------------------------------------

    apply_escalation_guardrails(
        ticket_data,
        result,
        confidence,
        expected_category,
    )

    # --------------------------------------------------------
    # Normalize response fields
    # --------------------------------------------------------

    tools_used = safe_string_list(
        result.get("tools_called", [])
    )

    blocked_tools = safe_string_list(
        result.get("tool_calls_blocked", [])
    )

    escalations = safe_dict_list(
        result.get("human_escalations", [])
    )

    citations = safe_dict_list(
        result.get("policy_citations", [])
    )

    outcome = result.get(
        "triage_outcome",
        "processed",
    )

    completed_at = datetime.now(
        timezone.utc
    ).isoformat()

    # --------------------------------------------------------
    # Persistent logging
    # --------------------------------------------------------

    logger.info(
        "Request completed | ticket_id=%s | category=%s | "
        "tools_called=%s | confidence=%s | outcome=%s | "
        "timestamp=%s",
        ticket_id,
        actual_category,
        ",".join(tools_used),
        confidence,
        outcome,
        completed_at,
    )

    # --------------------------------------------------------
    # Return structured response
    # --------------------------------------------------------

    return TriageResponse(
        ticket_id=result.get(
            "ticket_id",
            ticket_id,
        ),

        category=actual_category,

        draft_reply=result.get(
            "draft_reply",
            "Ticket processing could not be completed.",
        ),

        tools_used=tools_used,

        blocked_tool_requests=blocked_tools,

        human_escalations=escalations,

        policy_retrieval_required=bool(
            result.get(
                "policy_retrieval_required",
                False,
            )
        ),

        policy_retrieval_attempted=bool(
            result.get(
                "policy_retrieval_attempted",
                False,
            )
        ),

        policy_citations=citations,

        policy_citation_validation_passed=bool(
            result.get(
                "policy_citation_validation_passed",
                False,
            )
        ),

        safety_cap_reached=bool(
            result.get(
                "safety_cap_reached",
                False,
            )
        ),

        category_fallback_used=bool(
            result.get(
                "category_fallback_used",
                False,
            )
        ),

        confidence_score=confidence,

        confidence_method=(
            "Weighted primary-intent keyword heuristic; "
            "not a calibrated probability."
        ),

        triage_outcome=outcome,
    )


# ============================================================
# 11. HEALTH CHECK
# ============================================================

@app.get("/health")
def health_check():
    """Check whether TicketPilot API is running."""

    return {
        "status": "healthy",
        "application": "TicketPilot",
        "version": "4.1.0",
    }


# ============================================================
# 12. SINGLE-TICKET ENDPOINT
# ============================================================

@app.post(
    "/triage",
    response_model=TriageResponse,
)
def triage_ticket(
    ticket: TicketRequest,
    request: Request,
):
    """Process one support ticket."""

    client_host = (
        request.client.host
        if request.client is not None
        else "unknown"
    )

    # One HTTP request consumes one rate-limit slot.
    enforce_rate_limit(client_host)

    return process_ticket_data(
        ticket.model_dump()
    )


# ============================================================
# 13. BATCH ENDPOINT
# ============================================================

@app.post(
    "/triage/batch",
    response_model=BatchTriageResponse,
)
def triage_batch(
    batch: BatchTicketRequest,
    request: Request,
):
    """
    Process up to ten tickets in one HTTP request.

    Processing is sequential to:
    - Reuse the exact same agent pipeline.
    - Keep Gemini request pacing controlled.
    - Capture accurate per-ticket latency.
    - Continue when an individual ticket fails.

    A batch counts as one HTTP request for the API-level
    per-client rate limiter.
    """

    client_host = (
        request.client.host
        if request.client is not None
        else "unknown"
    )

    enforce_rate_limit(client_host)

    batch_started = time.perf_counter()

    ticket_results: list[BatchTicketResult] = []

    succeeded = 0
    failed = 0

    logger.info(
        "Batch started | client=%s | ticket_count=%s",
        client_host,
        len(batch.tickets),
    )

    for ticket in batch.tickets:

        ticket_started = time.perf_counter()

        try:

            # Use exactly the same internal processing function
            # as POST /triage.

            response = process_ticket_data(
                ticket.model_dump()
            )

            ticket_latency = round(
                (time.perf_counter() - ticket_started)
                * 1000,
                2,
            )

            ticket_results.append(
                BatchTicketResult(
                    ticket_id=ticket.ticket_id,
                    status="success",
                    latency_ms=ticket_latency,
                    result=response,
                    error=None,
                )
            )

            succeeded += 1

        except HTTPException as exc:

            ticket_latency = round(
                (time.perf_counter() - ticket_started)
                * 1000,
                2,
            )

            ticket_results.append(
                BatchTicketResult(
                    ticket_id=ticket.ticket_id,
                    status="failed",
                    latency_ms=ticket_latency,
                    result=None,
                    error=str(exc.detail),
                )
            )

            failed += 1

            logger.error(
                "Batch ticket failed | ticket_id=%s | "
                "http_status=%s | error=%s",
                ticket.ticket_id,
                exc.status_code,
                exc.detail,
            )

        except Exception as exc:

            ticket_latency = round(
                (time.perf_counter() - ticket_started)
                * 1000,
                2,
            )

            ticket_results.append(
                BatchTicketResult(
                    ticket_id=ticket.ticket_id,
                    status="failed",
                    latency_ms=ticket_latency,
                    result=None,
                    error="Unexpected ticket processing failure.",
                )
            )

            failed += 1

            logger.exception(
                "Unexpected batch failure | ticket_id=%s | "
                "error_type=%s",
                ticket.ticket_id,
                type(exc).__name__,
            )

    total_latency = round(
        (time.perf_counter() - batch_started)
        * 1000,
        2,
    )

    logger.info(
        "Batch completed | total=%s | succeeded=%s | "
        "failed=%s | latency_ms=%s",
        len(batch.tickets),
        succeeded,
        failed,
        total_latency,
    )

    return BatchTriageResponse(
        total_tickets=len(batch.tickets),
        succeeded=succeeded,
        failed=failed,
        total_latency_ms=total_latency,
        results=ticket_results,
    )
