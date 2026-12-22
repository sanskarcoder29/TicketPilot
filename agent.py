
"""
TicketPilot - Multi-Tool Support Ticket Triage Agent

Features:
- Five application-defined Python tools, including human escalation and policy retrieval.
- Manual multi-round Gemini function calling.
- Five-round safety cap.
- Bounded retries for transient API errors.
- Rate-limit-aware request pacing.
- Incremental result saving.
- Failed-ticket recovery without reprocessing successes.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types

from tools import classify_ticket_category, execute_tool


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent

TICKETS_FILE = PROJECT_DIR / "tickets.json"
RESULTS_FILE = PROJECT_DIR / "triage_results.json"

load_dotenv(PROJECT_DIR / ".env")

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MODEL_NAME = "gemini-3.5-flash-lite"

MAX_TOOL_ROUNDS = 5

MAX_OUTPUT_TOKENS = 700

REQUEST_TIMEOUT_MS = 60000


# ============================================================
# 2. API RELIABILITY CONFIGURATION
# ============================================================

# Keep requests comfortably below the observed 15 RPM limit.
MIN_REQUEST_INTERVAL_SECONDS = 6.5

# Maximum total attempts = 1 initial request + 2 retries.
MAX_API_RETRIES = 2

# Minimum wait when a 429 error does not provide RetryInfo.
RATE_LIMIT_DEFAULT_WAIT = 45.0

# Retryable HTTP status codes.
RETRYABLE_STATUS_CODES = {
    408,
    429,
    500,
    502,
    503,
    504,
    529,
}

_LAST_REQUEST_START: float | None = None


# ============================================================
# 3. SYSTEM PROMPT
# ============================================================

SYSTEM_PROMPT = """
You are TicketPilot, an intelligent customer support
ticket triage agent.

Your responsibilities are to understand support tickets,
gather information using available Python tools,
classify customer issues, and draft accurate replies.

AVAILABLE TOOLS:

1. lookup_order_status(order_id)
   Retrieves order and shipping information.

2. classify_ticket_category(text)
   Classifies a ticket as billing, shipping, bug, or other.

3. check_refund_eligibility(order_id)
   Checks simulated refund-review eligibility.

4. escalate_to_human(reason)
   Records a simulated human-review request in the ticket result.
   It does not contact or notify a real person.

5. search_policy_docs(query, top_k=3)
   Searches fictional TicketPilot policy documents and returns the relevant
   source text, source filename, chunk ID, and similarity score.

MANDATORY INSTRUCTIONS:

1. ALWAYS call classify_ticket_category for every ticket.
   Use the returned category in the final triage result.

2. When a ticket contains a clear, non-empty order_id,
   ALWAYS call lookup_order_status before replying.

3. Call check_refund_eligibility ONLY when the customer
   explicitly requests a product refund or return.
   An order ID must be available.

4. For explicit product refund or return requests, use both
   order lookup and refund eligibility when an order ID is
   available. Refund eligibility is not refund approval.

5. DUPLICATE-PAYMENT AND PAYMENT-DISPUTE RULES:
   - Classify duplicate-charge complaints as billing.
   - If a clear order ID is provided, call
     lookup_order_status for order context.
   - NEVER call check_refund_eligibility for duplicate
     charges, unauthorized charges, multiple charges,
     failed payments, or payment transaction disputes.
   - The available tools cannot inspect payment transactions
     or confirm whether a duplicate charge occurred.
   - Explain this limitation honestly and suggest that the
     customer contact the appropriate secure billing-support
     channel with transaction reference, date, and amount.

6. If a ticket contains conflicting order IDs and no
   authoritative order_id is provided, do not guess.
   Ask the customer to clarify the correct order ID.

7. Never invent order information, tracking details,
   delivery dates, payment outcomes, or refund decisions.

8. Refund eligibility means eligibility for review only.
   It does not mean that a refund has been approved
   or processed.

9. Never claim that you have escalated a ticket,
   contacted a finance team, sent a notification,
   changed an address, or performed any external action
   unless an actual tool has performed that action.

10. Use escalate_to_human(reason) when a ticket cannot be
    safely resolved with the available tools, when critical
    facts conflict, when payment/security review is required,
    or when tool results are incomplete or contradictory.

11. Escalate duplicate-payment and unauthorized-payment
    complaints because the available tools cannot inspect
    payment transactions. For these tickets, classify the
    issue and retrieve order context when an order ID exists,
    then create a human-review record.

12. Escalate conflicting order information when the correct
    order cannot be established. Do not guess which order is
    authoritative.

13. Do not escalate routine tickets that can be accurately
    resolved using the available tools. Call the escalation
    tool at most once per ticket.

14. The escalation tool creates a SIMULATED local review
    record in the project results. It does not notify, contact,
    or assign a real human agent. Never say that you have routed,
    forwarded, sent, assigned, or escalated a request to a real person.
    Do not imply that a real team has received the ticket. Explain that
    the record is simulated and direct the customer to the official
    support channel for actual assistance.

15. Do not call the same tool repeatedly when its result
    already provides the required information.

16. Use tool outputs as the source of factual information.

17. The final answer must be a short, polite,
    professional customer-facing draft.

18. Do not expose internal tool names or implementation
    details in the customer-facing reply.

19. If information is missing or a tool fails,
    communicate the limitation honestly.

20. POLICY-GROUNDED RESPONSE RULES:
    - For any ticket asking about or mentioning a refund, return,
      exchange, warranty, price matching, cancellation, shipping,
      shipment, tracking, delivery delay, policy, deadline, delivery
      window, or policy processing period, call search_policy_docs
      BEFORE drafting the customer response.
    - Search using the customer's actual question.
    - Use only retrieved policy text for company-policy claims.
    - Put an exact source filename and chunk ID inline immediately after
      every policy claim it supports, using (filename#chunk-001) format.
    - Cite only chunks that directly support the specific claim. Do not
      label every top-k retrieved chunk as a source used.
    - If retrieval says found=false, or the retrieved text does not answer
      the question, state that the policy cannot be confirmed from the
      available documents. Do not infer or invent a rule.
    - These are fictional TicketPilot demonstration policies, not actual
      SkillMe or real-company policies.

21. Do not state a policy deadline, exception, fee, guarantee, or
    processing period unless retrieved text explicitly supports it.

22. TECHNICAL SUPPORT EVIDENCE BOUNDARIES:
    - Never claim that the company, team, or engineering staff is aware
      of a known incident, outage, login instability, or defect unless
      an application tool or approved source explicitly confirms it.
    - Never claim that a team is investigating, fixing, or has resolved
      an issue unless a tool explicitly confirms that action.
    - Do not present generic troubleshooting suggestions such as clearing
      caches, reinstalling, updating, or restarting as approved company
      instructions unless an approved technical document supports them.
    - When no verified technical troubleshooting guidance is available,
      acknowledge the reported symptom, state that its cause and any
      approved fix cannot be confirmed, and ask for diagnostic details
      such as app version, device/OS, reproduction steps, and exact error.
    - Do not invent incident awareness or troubleshooting procedures.
"""


# ============================================================
# 4. FUNCTION DECLARATIONS
# ============================================================

def build_tool() -> types.Tool:
    """Declare the five TicketPilot application tools."""

    order_lookup = types.FunctionDeclaration(

        name="lookup_order_status",

        description=(
            "Retrieve product, shipping status, estimated "
            "delivery, and tracking details for a customer "
            "order using its unique order ID."
        ),

        parameters_json_schema={

            "type": "object",

            "properties": {

                "order_id": {
                    "type": "string",
                    "description": "Customer order identifier.",
                }

            },

            "required": ["order_id"],

        },

    )

    ticket_classifier = types.FunctionDeclaration(

        name="classify_ticket_category",

        description=(
            "Classify a customer support ticket into billing, "
            "shipping, bug, or other using the ticket subject "
            "and body. Refund requests, payment problems, "
            "and duplicate charges should be categorized "
            "as billing."
        ),

        parameters_json_schema={

            "type": "object",

            "properties": {

                "text": {
                    "type": "string",
                    "description": (
                        "Combined customer ticket subject and body."
                    ),
                }

            },

            "required": ["text"],

        },

    )

    refund_checker = types.FunctionDeclaration(

        name="check_refund_eligibility",

        description=(
            "Check whether an order qualifies for simulated "
            "merchandise refund review. Use ONLY for explicit "
            "product refund or return requests. Do NOT use for "
            "duplicate charges, unauthorized charges, failed "
            "payments, or payment transaction disputes. "
            "This tool cannot inspect payment transactions and "
            "does not approve or process an actual refund."
        ),

        parameters_json_schema={

            "type": "object",

            "properties": {

                "order_id": {
                    "type": "string",
                    "description": "Customer order identifier.",
                }

            },

            "required": ["order_id"],

        },

    )

    human_escalation = types.FunctionDeclaration(

        name="escalate_to_human",

        description=(
            "Create a simulated human-review record when a support "
            "ticket cannot be safely resolved, when important facts "
            "conflict, or when specialist review is required. Use this "
            "for duplicate-payment disputes because the available tools "
            "cannot inspect payment transactions. This tool records the "
            "reason locally in TicketPilot results; it does NOT notify "
            "or contact a real human agent. Call it at most once per ticket."
        ),

        parameters_json_schema={

            "type": "object",

            "properties": {

                "reason": {
                    "type": "string",
                    "description": (
                        "Concise, factual explanation of why this ticket "
                        "requires human review. Do not include secrets or "
                        "unnecessary personal information."
                    ),
                }

            },

            "required": ["reason"],

        },

    )

    policy_search = types.FunctionDeclaration(

        name="search_policy_docs",

        description=(
            "Search the TicketPilot demonstration policy knowledge base "
            "for refund, return, shipping, billing, cancellation, or "
            "escalation rules. Call this BEFORE drafting any reply that "
            "mentions a policy rule, refund condition, deadline, or "
            "processing period. Use only retrieved text and cite the "
            "returned source filename and chunk ID. If found is false, "
            "say the policy cannot be confirmed. These are fictional "
            "learning-project policies, not real SkillMe policies."
        ),

        parameters_json_schema={
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The customer's specific policy question.",
                },
                "top_k": {
                    "type": "integer",
                    "description": "Maximum policy chunks to return (1 to 10).",
                },
            },
            "required": ["query"],
        },

    )

    return types.Tool(

        function_declarations=[
            order_lookup,
            ticket_classifier,
            refund_checker,
            human_escalation,
            policy_search,
        ]

    )


TICKETPILOT_TOOL = build_tool()


# ============================================================
# 5. GEMINI GENERATION CONFIGURATION
# ============================================================

def build_generation_config(
    disable_tools: bool = False,
) -> types.GenerateContentConfig:
    """Configure manual Gemini function calling."""

    mode = "NONE" if disable_tools else "AUTO"

    return types.GenerateContentConfig(

        system_instruction=SYSTEM_PROMPT,

        tools=[TICKETPILOT_TOOL],

        tool_config=types.ToolConfig(

            function_calling_config=(
                types.FunctionCallingConfig(
                    mode=mode
                )
            ),

        ),

        automatic_function_calling=(
            types.AutomaticFunctionCallingConfig(
                disable=True
            )
        ),

        temperature=0.2,

        max_output_tokens=MAX_OUTPUT_TOKENS,

    )


# ============================================================
# 6. ERROR IDENTIFICATION
# ============================================================

def get_http_status(error: Exception) -> int | None:
    """Extract an HTTP status code from a Gemini exception."""

    for attribute in ("code", "status_code"):

        value = getattr(error, attribute, None)

        try:

            if value is not None:
                return int(value)

        except (TypeError, ValueError):
            pass

    message = str(error).upper()

    markers = {

        429: ("429", "RESOURCE_EXHAUSTED"),

        503: ("503", "UNAVAILABLE"),

        408: ("408", "REQUEST_TIMEOUT"),

        500: ("500", "INTERNAL"),

        502: ("502", "BAD_GATEWAY"),

        504: ("504", "GATEWAY_TIMEOUT"),

        529: ("529", "OVERLOADED"),

    }

    for status_code, keywords in markers.items():

        if any(keyword in message for keyword in keywords):
            return status_code

    return None


def extract_retry_delay(error: Exception) -> float | None:
    """
    Extract the server-provided retry delay when present.

    Supports messages containing:
    retryDelay: '41s'
    Please retry in 41.2s
    """

    message = str(error)

    patterns = [

        r"retryDelay['\"]?\s*:\s*['\"]?"
        r"(\d+(?:\.\d+)?)s",

        r"retry\s+in\s+"
        r"(\d+(?:\.\d+)?)\s*s",

    ]

    for pattern in patterns:

        match = re.search(
            pattern,
            message,
            flags=re.IGNORECASE,
        )

        if match:

            try:
                return float(match.group(1))
            except ValueError:
                pass

    return None


# ============================================================
# 7. REQUEST PACING
# ============================================================

def wait_for_request_slot() -> None:
    """
    Maintain a minimum interval between outgoing
    Gemini API request attempts.
    """

    global _LAST_REQUEST_START

    now = time.monotonic()

    if _LAST_REQUEST_START is not None:

        elapsed = now - _LAST_REQUEST_START

        remaining = (
            MIN_REQUEST_INTERVAL_SECONDS - elapsed
        )

        if remaining > 0:

            print(
                f"[RATE LIMITER] Waiting "
                f"{remaining:.1f} seconds before next request."
            )

            time.sleep(remaining)

    _LAST_REQUEST_START = time.monotonic()


# ============================================================
# 8. SAFE GEMINI REQUEST WITH RETRIES
# ============================================================

def generate_content_with_retry(
    client: genai.Client,
    **request_arguments: Any,
) -> Any:
    """
    Send a Gemini request with request pacing and
    bounded retries for transient errors.

    HTTP 429:
        Respect the provider's suggested retry delay.

    HTTP 503 and other retryable errors:
        Use bounded exponential backoff.

    Non-retryable errors:
        Raise immediately.
    """

    total_attempts = MAX_API_RETRIES + 1

    for attempt in range(total_attempts):

        wait_for_request_slot()

        try:

            print("[GEMINI] Sending content generation request...")

            response = client.models.generate_content(
                **request_arguments
            )

            return response

        except Exception as error:

            status = get_http_status(error)

            retry_available = (
                attempt < MAX_API_RETRIES
            )

            if (
                status not in RETRYABLE_STATUS_CODES
                or not retry_available
            ):

                print(
                    "[GEMINI ERROR] Request could not be completed."
                )

                raise

            if status == 429:

                server_delay = extract_retry_delay(error)

                if server_delay is None:

                    delay = RATE_LIMIT_DEFAULT_WAIT

                else:

                    delay = max(
                        server_delay,
                        RATE_LIMIT_DEFAULT_WAIT,
                    )

                delay += random.uniform(1.0, 3.0)

            else:

                delay = min(
                    4.0 * (2 ** attempt),
                    30.0,
                )

                delay += random.uniform(0.5, 1.5)

            print("\n[GEMINI RETRY WARNING]")

            print("HTTP status:", status)

            print(
                f"Retry attempt: {attempt + 1}/"
                f"{MAX_API_RETRIES}"
            )

            print(
                f"Waiting {delay:.1f} seconds before retry."
            )

            time.sleep(delay)

    raise RuntimeError(
        "Gemini request failed after all retry attempts."
    )


# ============================================================
# 9. GEMINI CLIENT
# ============================================================

def create_client() -> genai.Client:
    """Create a Gemini client with application-managed retries."""

    if not API_KEY:

        raise RuntimeError(
            "Gemini API key not found. Check your local .env file."
        )

    return genai.Client(

        api_key=API_KEY,

        http_options=types.HttpOptions(

            timeout=REQUEST_TIMEOUT_MS,

            # One SDK attempt. The application above manages
            # retries and respects the server's retry delay.
            retry_options=types.HttpRetryOptions(
                attempts=1
            ),

        ),

    )


# ============================================================
# 10. TICKET DATA VALIDATION
# ============================================================

def load_tickets() -> list[dict[str, Any]]:
    """Load and validate tickets.json."""

    if not TICKETS_FILE.exists():

        raise FileNotFoundError(
            f"Ticket dataset not found: {TICKETS_FILE}"
        )

    with TICKETS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        tickets = json.load(file)

    if not isinstance(tickets, list):

        raise ValueError(
            "tickets.json must contain a JSON array."
        )

    required_fields = {

        "ticket_id",
        "subject",
        "body",
        "customer_email",
        "order_id",

    }

    seen_ids = set()

    for index, ticket in enumerate(
        tickets,
        start=1,
    ):

        if not isinstance(ticket, dict):

            raise ValueError(
                f"Ticket {index} must be a JSON object."
            )

        missing_fields = (
            required_fields - ticket.keys()
        )

        if missing_fields:

            raise ValueError(
                f"Ticket {index} is missing fields: "
                f"{sorted(missing_fields)}"
            )

        ticket_id = ticket["ticket_id"]

        if (
            not isinstance(ticket_id, str)
            or not ticket_id.strip()
        ):

            raise ValueError(
                f"Ticket {index} has an invalid ticket ID."
            )

        if ticket_id in seen_ids:

            raise ValueError(
                f"Duplicate ticket ID: {ticket_id}"
            )

        seen_ids.add(ticket_id)

        for field in ("subject", "body"):

            if not isinstance(ticket[field], str):

                raise ValueError(
                    f"Invalid {field} in {ticket_id}"
                )

        order_id = ticket["order_id"]

        if (
            order_id is not None
            and not isinstance(order_id, str)
        ):

            raise ValueError(
                f"Invalid order ID in {ticket_id}"
            )

    return tickets


# ============================================================
# 11. RESULT FILE MANAGEMENT
# ============================================================

def load_existing_results() -> list[dict[str, Any]]:
    """Read previously saved ticket results."""

    if not RESULTS_FILE.exists():
        return []

    with RESULTS_FILE.open(
        "r",
        encoding="utf-8",
    ) as file:

        results = json.load(file)

    if not isinstance(results, list):

        raise ValueError(
            "triage_results.json must contain a JSON array."
        )

    return results


def save_results(
    results: list[dict[str, Any]],
) -> None:
    """
    Save results atomically.

    If processing is interrupted, the previous complete
    results file remains available.
    """

    temporary_file = RESULTS_FILE.with_suffix(".tmp")

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            results,
            file,
            indent=2,
            ensure_ascii=False,
        )

    temporary_file.replace(RESULTS_FILE)


# ============================================================
# 12. TICKET PROMPT
# ============================================================

def build_ticket_prompt(
    ticket: dict[str, Any],
) -> str:
    """Build the ticket request and conditionally require policy retrieval."""
    ticket_json = json.dumps(ticket, indent=2, ensure_ascii=False)
    base_prompt = (
        "Process the following customer support ticket.\n\n"
        f"{ticket_json}\n\n"
        "Important execution requirements:\n"
        "- Always classify the ticket.\n"
        "- If a clear order_id is provided, retrieve its order details.\n"
        "- Use check_refund_eligibility only for explicit product "
        "refund or return requests.\n"
        "- NEVER use check_refund_eligibility for duplicate charges, "
        "unauthorized charges, failed payments, or payment disputes.\n"
        "- For duplicate-payment complaints, explain that available "
        "tools cannot verify payment transactions and create a simulated "
        "human-review record with escalate_to_human.\n"
        "- Do not escalate routine issues that the tools can resolve.\n"
        "- Escalation is simulated and does not notify a real person.\n"
        "- Use actual tool results in your final reply.\n"
        "- For technical/app errors, never claim the company is aware of a "
        "known incident or recommend cache clearing, restarting, or app "
        "updates as approved fixes unless an approved source confirms it.\n"
        "- If no verified technical guidance exists, acknowledge the symptom, "
        "say the cause and approved fix cannot be confirmed, and request "
        "app version, device/OS, reproduction steps, and exact error.\n"
        "- Never claim an external action was performed unless a tool "
        "actually performed it.\n"
        "- Return a short, professional customer-facing reply.\n"
    )
    if requires_policy_retrieval(ticket):
        base_prompt += (
            "- POLICY RETRIEVAL IS REQUIRED for this ticket. Call "
            "search_policy_docs before drafting the customer response.\n"
            "- Cite retrieved policy source filenames and chunk IDs.\n"
            "- If no sufficiently relevant rule is found, say the policy "
            "cannot be confirmed. Do not invent a policy.\n"
        )
    else:
        base_prompt += (
            "- Call search_policy_docs only if a documented policy "
            "rule is needed to answer this ticket.\n"
        )
    return base_prompt


# ============================================================
# 13. REQUEST DISPATCHER
# ============================================================

def send_generation_request(
    client: Any,
    request_fn: Any,
    **kwargs: Any,
) -> Any:
    """
    Use rate-limited retries in live execution.

    Direct execution remains available for deterministic
    local tests using a fake Gemini client.
    """

    if request_fn is None:

        return client.models.generate_content(
            **kwargs
        )

    return request_fn(
        client,
        **kwargs,
    )


# ============================================================
# 14. TICKET-SPECIFIC TOOL POLICY
# ============================================================

DUPLICATE_PAYMENT_PATTERNS = (
    r"\bcharged\s+(?:twice|two\s+times|more\s+than\s+once)\b",
    r"\b(?:duplicate|duplicated|double)\s+(?:charge|charges|payment|payments|transaction|transactions)\b",
    r"\b(?:two|multiple|extra)\s+charges?\b",
    r"\bcharged\s+again\b",
    r"\bdouble\s+charged\b",
    r"\bpayment\s+(?:was\s+)?duplicated\b",
)

POLICY_RETRIEVAL_PATTERNS = (
    r"\brefund\b",
    r"\breturns?\b",
    r"\bexchange\b",
    r"\bwarranty\b",
    r"\bprice[\s-]*match(?:ing)?\b",
    r"\bpolic(?:y|ies)\b",
    r"\bdeadline\b",
    r"\btimeframe\b",
    r"\bprocessing time\b",
    r"\bworking days\b",
    r"\bbusiness days\b",
    r"\bdelivery\b",
    r"\bshipping\b",
    r"\bshipment\b",
    r"\btracking\b",
    r"\bdelay(?:ed|s|ing)?\b",
    r"\bcancel(?:lation|led|ed|ing)?\b",
    r"\breturn window\b",
    r"\bduplicate\s+(?:charge|payment|transaction)\b",
    r"\bcharged\s+(?:twice|two\s+times)\b",
    r"\bpayment\s+(?:failed|failure|dispute)\b",
    r"\bmoney\s+(?:was\s+)?deducted\b",
    r"\bunauthori[sz]ed\s+(?:charge|payment|transaction)\b",
    r"\btransaction\s+dispute\b",
)


def requires_policy_retrieval(ticket: dict[str, Any]) -> bool:
    """Identify tickets whose answer requires a documented policy rule."""
    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}"
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in POLICY_RETRIEVAL_PATTERNS
    )


def build_policy_search_query(ticket: dict[str, Any]) -> str:
    """Create a focused query using the ticket subject and body."""
    subject = str(ticket.get("subject", "")).strip()
    body = str(ticket.get("body", "")).strip()
    return f"Customer policy question: {subject}. Details: {body}".strip()[:1200]


def summarize_policy_retrieval(
    query: str,
    tool_result: Any,
) -> dict[str, Any]:
    """Keep citations and retrieved chunk text for auditable replies."""
    if not isinstance(tool_result, dict):
        return {
            "query": query,
            "found": False,
            "citations": [],
            "retrieved_chunks": [],
            "error": "Retrieval returned an unexpected response format.",
        }

    # Prefer the retriever's explicit citation list. Some tool wrappers can
    # return an empty list while still including valid retrieved results, so
    # fall back to result metadata when the explicit list is empty or invalid.
    citations = tool_result.get("citations")
    if not isinstance(citations, list):
        citations = []

    normalized_citations = []
    seen_citations: set[tuple[str, str]] = set()

    def add_normalized_citation(citation: Any) -> None:
        if not isinstance(citation, dict):
            return

        source = citation.get("source")
        chunk_id = citation.get("chunk_id")

        if (
            not isinstance(source, str)
            or not source.strip()
            or not isinstance(chunk_id, str)
            or not chunk_id.strip()
        ):
            return

        key = (source.strip(), chunk_id.strip())
        if key in seen_citations:
            return

        seen_citations.add(key)
        normalized_citations.append({
            "source": key[0],
            "chunk_id": key[1],
            "similarity": citation.get("similarity"),
        })

    for citation in citations:
        add_normalized_citation(citation)

    # Do not lose traceable source metadata merely because the `citations`
    # field exists but is empty. Only copy source/chunk IDs actually returned
    # by the retrieval tool; never manufacture citation identifiers.
    if not normalized_citations:
        for item in tool_result.get("results", []):
            add_normalized_citation(item)

    retrieved_chunks = []
    for item in tool_result.get("results", []):
        if isinstance(item, dict):
            retrieved_chunks.append({
                "source": item.get("source"),
                "chunk_id": item.get("chunk_id"),
                "similarity": item.get("similarity"),
                "text": item.get("text", ""),
            })

    return {
        "query": query,
        "found": bool(tool_result.get("found")),
        "best_similarity": tool_result.get("best_similarity"),
        "minimum_similarity": tool_result.get("minimum_similarity"),
        "citations": normalized_citations,
        "retrieved_chunks": retrieved_chunks,
        "message": tool_result.get("message"),
        "error": tool_result.get("error"),
    }


def build_policy_evidence_message(
    ticket: dict[str, Any],
    retrieval_record: dict[str, Any],
) -> str:
    """Give Gemini actual retrieved text and explicit evidence boundaries."""
    if retrieval_record.get("error"):
        instruction = (
            "Policy retrieval encountered an error. Do not make a policy "
            "claim. Tell the customer the policy cannot currently be "
            "confirmed from the available documents."
        )
    elif not retrieval_record.get("found"):
        instruction = (
            "No sufficiently relevant policy evidence was found. Do not "
            "invent or infer a rule. State that the policy cannot be "
            "confirmed from the available documents."
        )
    else:
        instruction = (
            "Use only the retrieved policy chunk text for policy claims. "
            "Do not infer conditions absent from the text. Place an inline "
            "citation immediately after each policy claim using the exact "
            "source filename and chunk ID, for example "
            "(refund_policy.txt#chunk-001). Cite a chunk only when its text "
            "directly supports that specific claim. Do not list every retrieved "
            "chunk as a source used. If the retrieved text does not answer "
            "the question, say it cannot be confirmed."
        )

    return (
        "APPLICATION POLICY-RETRIEVAL CHECK\n"
        f"Ticket ID: {ticket.get('ticket_id', 'UNKNOWN')}\n"
        f"Instruction: {instruction}\n"
        "Retrieval record:\n"
        + json.dumps(retrieval_record, indent=2, ensure_ascii=False)
    )


def strip_generated_policy_sources_footer(reply: str) -> str:
    """Remove a model-generated source list before auditing inline citations.

    Gemini may list all retrieved chunks under a generic "Policy sources used"
    footer, even when only one chunk supports the actual reply. That footer is
    not evidence of which chunks supported individual claims, so it is removed
    and rebuilt from exact inline citations found in the reply body.
    """
    if not isinstance(reply, str) or not reply:
        return ""

    footer_pattern = re.compile(
        r"(?im)^\s*(?:policy sources used|policy sources|sources used)\s*:\s*$"
    )
    match = footer_pattern.search(reply)
    if match:
        return reply[:match.start()].rstrip()
    return reply.rstrip()


def collect_policy_citations(
    policy_retrievals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return unique citations available from successful retrievals.

    These are *retrieved candidates*, not necessarily sources used in the
    final answer. Use extract_cited_policy_citations for actual citations.
    """
    seen: set[tuple[str, str]] = set()
    citations: list[dict[str, Any]] = []
    for retrieval in policy_retrievals:
        if not isinstance(retrieval, dict) or not retrieval.get("found"):
            continue
        for citation in retrieval.get("citations", []):
            if not isinstance(citation, dict):
                continue
            source = citation.get("source")
            chunk_id = citation.get("chunk_id")
            if not isinstance(source, str) or not isinstance(chunk_id, str):
                continue
            key = (source, chunk_id)
            if key not in seen:
                seen.add(key)
                citations.append({
                    "source": source,
                    "chunk_id": chunk_id,
                    "similarity": citation.get("similarity"),
                })
    return citations


def extract_cited_policy_citations(
    reply: str,
    policy_retrievals: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep only retrieved citations explicitly used inline in the reply body.

    A citation is counted as used only when its exact chunk ID appears in the
    body before any generic model-generated source footer. This prevents a
    footer that merely repeats every top-k retrieval from overstating sources.
    """
    body = strip_generated_policy_sources_footer(reply)
    retrieved = collect_policy_citations(policy_retrievals)
    return [
        citation
        for citation in retrieved
        if citation["chunk_id"] in body
    ]


def build_safe_policy_decline_reply(
    ticket: dict[str, Any],
) -> str:
    """Create a safe reply when required policy evidence cannot be cited."""
    subject = str(ticket.get("subject", "your request")).strip()
    if not subject:
        subject = "your request"

    if is_payment_transaction_issue(ticket):
        return (
            "Hello,\n\n"
            f"Thank you for contacting support about: {subject}.\n\n"
            "The available TicketPilot tools cannot inspect payment transactions "
            "or verify whether a duplicate charge occurred. I also cannot confirm "
            "a billing-policy outcome from the policy evidence retrieved for this "
            "request. Please contact the appropriate secure billing-support "
            "channel with the transaction reference, date, and amount so the "
            "payment details can be reviewed.\n\n"
            "Best regards,\nTicketPilot Support Team"
        )

    return (
        "Hello,\n\n"
        f"Thank you for contacting support about: {subject}.\n\n"
        "I cannot confirm the requested policy details from the available "
        "policy evidence. I do not want to guess or provide an unsupported "
        "policy commitment. Please contact the appropriate official support "
        "channel for confirmation.\n\n"
        "Best regards,\nTicketPilot Support Team"
    )


def build_policy_citation_repair_message(
    ticket: dict[str, Any],
    draft_reply: str,
    policy_retrievals: list[dict[str, Any]],
) -> str:
    """Build a constrained evidence-only request to repair missing citations."""
    evidence: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    for retrieval in policy_retrievals:
        if not isinstance(retrieval, dict) or not retrieval.get("found"):
            continue

        for chunk in retrieval.get("retrieved_chunks", []):
            if not isinstance(chunk, dict):
                continue

            source = chunk.get("source")
            chunk_id = chunk.get("chunk_id")
            chunk_text = chunk.get("text")

            if (
                not isinstance(source, str)
                or not source.strip()
                or not isinstance(chunk_id, str)
                or not chunk_id.strip()
                or not isinstance(chunk_text, str)
                or not chunk_text.strip()
            ):
                continue

            key = (source.strip(), chunk_id.strip())
            if key in seen:
                continue

            seen.add(key)
            evidence.append({
                "source": key[0],
                "chunk_id": key[1],
                "similarity": chunk.get("similarity"),
                "text": chunk_text,
            })

    ticket_context = {
        "ticket_id": ticket.get("ticket_id"),
        "subject": ticket.get("subject"),
        "body": ticket.get("body"),
        "order_id": ticket.get("order_id"),
    }

    return (
        "You are performing a citation audit for a customer-support draft.\n"
        "Return only a revised customer-facing reply. Do not return analysis.\n\n"
        "TICKET:\n"
        + json.dumps(ticket_context, indent=2, ensure_ascii=False)
        + "\n\nCURRENT DRAFT:\n"
        + (draft_reply or "")
        + "\n\nRETRIEVED POLICY EVIDENCE:\n"
        + json.dumps(evidence, indent=2, ensure_ascii=False)
        + "\n\nSTRICT RULES:\n"
        "- Use only the policy text shown above for policy statements.\n"
        "- Add an inline citation immediately after each policy claim that is "
        "directly supported by a retrieved chunk.\n"
        "- The citation must use the exact source filename and chunk ID, "
        "formatted as (source_filename#chunk-001).\n"
        "- Never invent, alter, or guess a source filename or chunk ID.\n"
        "- Do not cite a chunk unless its text directly supports the adjacent claim.\n"
        "- Do not turn a similarity score or retrieval result into a policy fact.\n"
        "- Preserve factual limitations in the current draft, especially that "
        "TicketPilot cannot inspect payment transactions.\n"
        "- Do not promise a refund, payment reversal, delivery date, or outcome.\n"
        "- If none of the retrieved chunks supports a policy statement needed "
        "to answer the ticket, state plainly that the policy cannot be confirmed "
        "from the available documents.\n"
        "- Do not add a generic list of all retrieved chunks as a source footer.\n"
        "- Do not claim that a real human was contacted or notified.\n"
    )


def repair_missing_policy_citations(
    ticket: dict[str, Any],
    draft_reply: str,
    policy_retrievals: list[dict[str, Any]],
    client: genai.Client,
    request_fn: Any = None,
) -> tuple[str, bool]:
    """Ask Gemini to add only evidence-supported inline citations.

    A repaired reply is accepted only if it includes an exact chunk ID that
    belongs to a successful retrieval for this ticket. If repair fails, the
    caller receives a conservative policy-decline reply instead.
    """
    available_citations = collect_policy_citations(policy_retrievals)
    has_text_evidence = any(
        isinstance(chunk, dict)
        and isinstance(chunk.get("text"), str)
        and chunk["text"].strip()
        for retrieval in policy_retrievals
        if isinstance(retrieval, dict) and retrieval.get("found")
        for chunk in retrieval.get("retrieved_chunks", [])
    )

    if not available_citations or not has_text_evidence:
        return build_safe_policy_decline_reply(ticket), False

    try:
        repair_message = build_policy_citation_repair_message(
            ticket,
            draft_reply,
            policy_retrievals,
        )
        response = send_generation_request(
            client,
            request_fn,
            model=MODEL_NAME,
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=repair_message)],
                )
            ],
            config=build_generation_config(disable_tools=True),
        )

        repaired_reply = (response.text or "").strip()
        verified_citations = extract_cited_policy_citations(
            repaired_reply,
            policy_retrievals,
        )

        if verified_citations:
            print(
                "[POLICY CITATION REPAIR] Accepted",
                len(verified_citations),
                "retrieved citation(s).",
            )
            return repaired_reply, True

        print(
            "[POLICY CITATION REPAIR] No exact retrieved chunk citation "
            "was produced. Using a safe policy decline."
        )
        return build_safe_policy_decline_reply(ticket), False

    except Exception as error:
        # A citation-repair failure must not turn a policy-required request
        # into an application crash or leave unsupported policy claims intact.
        print(
            "[POLICY CITATION REPAIR] Failed:",
            type(error).__name__,
        )
        return build_safe_policy_decline_reply(ticket), False


def add_policy_sources_to_reply(
    reply: str,
    policy_citations: list[dict[str, Any]],
) -> str:
    """Rebuild a concise source footer using only verified inline citations."""
    clean_reply = strip_generated_policy_sources_footer(reply)
    if not clean_reply or not policy_citations:
        return clean_reply

    source_lines = [
        f"- {item['source']} ({item['chunk_id']})"
        for item in policy_citations
    ]
    return (
        clean_reply
        + "\n\nPolicy citations used:\n"
        + "\n".join(source_lines)
    )


UNVERIFIED_TECHNICAL_CLAIM_PATTERNS = (
    r"\b(?:our|the)\s+team\s+is\s+aware\b",
    r"\bwe\s+are\s+aware\b",
    r"\bknown\s+(?:login\s+)?(?:issue|problem|outage|incident)\b",
    r"\b(?:we|our team)\s+(?:are|is)\s+investigating\b",
    r"\b(?:we|our team)\s+(?:have|has)\s+(?:identified|confirmed|resolved|fixed)\b",
    r"\bclear(?:ing)?\s+(?:your\s+)?(?:device|app|application)(?:['’]s)?\s+cache\b",
    r"\brestart(?:ing)?\s+(?:your\s+)?(?:device|app|application|phone)\b",
    r"\bupdate\s+(?:your\s+)?(?:app|application)\s+to\s+the\s+latest\s+version\b",
    r"\b(?:we|our team)\s+(?:will|'ll)\s+investigate\b",
)


def guard_unverified_technical_reply(
    reply: str,
    ticket: dict[str, Any],
    category: str,
) -> str:
    """Replace unsupported technical incident/troubleshooting claims."""
    if category != "bug" or not isinstance(reply, str):
        return reply

    if not any(
        re.search(pattern, reply, flags=re.IGNORECASE)
        for pattern in UNVERIFIED_TECHNICAL_CLAIM_PATTERNS
    ):
        return reply

    subject = str(ticket.get("subject", "the reported technical issue")).strip()
    return (
        "Hello,\n\n"
        f"Thank you for reporting: {subject}.\n\n"
        "The available TicketPilot demonstration records do not confirm "
        "whether this is a known incident and do not contain a verified "
        "troubleshooting procedure. I cannot confirm the cause or recommend "
        "a company-approved fix from the available information.\n\n"
        "Please share your app version, device model, operating-system "
        "version, the steps that reproduce the issue, and any exact error "
        "message. Please do not include passwords or one-time passcodes.\n\n"
        "Best regards,\nTicketPilot Support Team"
    )


SIMULATED_ESCALATION_ACTION_PATTERNS = (
    # First-person or application claims that a real-world action occurred.
    r"\b(?:i|we|our system|ticketpilot|our team)\b[^.!?\n]{0,180}\b(?:routed|forwarded|sent|escalated|submitted|assigned|notified|contacted|opened)\b[^.!?\n]*[.!?]?",
    r"\b(?:your|the)\s+(?:request|ticket|case)\b[^.!?\n]{0,140}\b(?:was|were|has been|have been)\s+(?:routed|forwarded|sent|escalated|submitted|assigned|opened)\b[^.!?\n]*[.!?]?",
    r"\b(?:a|the)\s+(?:human|support|finance)\s+(?:team|agent|specialist|reviewer)\b[^.!?\n]{0,100}\b(?:has been|have been|was|were)\s+(?:notified|contacted|assigned|alerted)\b[^.!?\n]*[.!?]?",
)


SIMULATED_DISCLOSURE_PARAGRAPH_PATTERNS = (
    r"\btransparency\s+note\s*:",
    r"\bsimulated\s+(?:(?:local\s+)?review\s+(?:record|note)|(?:local\s+)?(?:human[- ]review\s+)?(?:record|note))\b",
    r"\bno\s+real\s+(?:employee|human|support\s+agent)\b",
    r"\bdoes\s+not\s+(?:contact|notify|assign|route)\b[^.\n]{0,120}\b(?:real|human|employee|agent)\b",
    r"\bdoes\s+not\s+contact\s+or\s+notify\s+a\s+real\s+human\b",
    r"\bdemonstration\s+learning\s+project\b[^.\n]{0,160}\b(?:contact|notify)\b",
)


def enforce_simulated_escalation_disclosure(
    reply: str,
    human_escalations: list[dict[str, Any]] | None,
) -> str:
    """Ensure an escalated reply contains exactly one honest disclosure.

    The escalation tool only writes a simulated local record. This guard:
    1. rewrites language that implies a real-world routing/notification action;
    2. removes model-generated simulated-escalation disclosure paragraphs;
    3. appends one canonical transparency paragraph.

    This avoids duplicate disclosures while keeping the limitation explicit.
    """
    if not isinstance(reply, str):
        reply = ""

    if not human_escalations:
        return reply

    corrected = reply
    action_replacement = "A simulated local review note was recorded in TicketPilot."

    for pattern in SIMULATED_ESCALATION_ACTION_PATTERNS:
        corrected = re.sub(
            pattern,
            action_replacement,
            corrected,
            flags=re.IGNORECASE,
        )

    # Drop complete paragraphs that already explain simulated escalation.
    # A single canonical paragraph is added below, preventing repeated notes.
    paragraphs = re.split(r"\n\s*\n", corrected)
    retained_paragraphs = []
    for paragraph in paragraphs:
        if not paragraph.strip():
            continue
        if any(
            re.search(pattern, paragraph, flags=re.IGNORECASE)
            for pattern in SIMULATED_DISCLOSURE_PARAGRAPH_PATTERNS
        ):
            continue
        retained_paragraphs.append(paragraph.strip())

    corrected = "\n\n".join(retained_paragraphs).strip()

    canonical_disclosure = (
        "Transparency note: TicketPilot records this review request locally "
        "for demonstration purposes only. It does not contact, notify, or "
        "assign a real employee. For actual assistance, please contact the "
        "appropriate official support channel directly."
    )

    if corrected:
        corrected += "\n\n" + canonical_disclosure
    else:
        corrected = canonical_disclosure

    return re.sub(r"\n{3,}", "\n\n", corrected).strip()


def is_explicit_policy_decline(reply: str) -> bool:
    """Return True when the reply clearly declines to assert an unsupported rule."""
    if not isinstance(reply, str):
        return False
    decline_patterns = (
        r"\bcannot be confirmed\b",
        r"\bcannot confirm\b",
        r"\bnot covered by the available (?:policy )?documents\b",
        r"\bavailable (?:policy )?documents do not cover\b",
        r"\bdo not contain a verified troubleshooting procedure\b",
    )
    return any(
        re.search(pattern, reply, flags=re.IGNORECASE)
        for pattern in decline_patterns
    )


ALLOWED_TOOL_NAMES = {
    "lookup_order_status",
    "classify_ticket_category",
    "check_refund_eligibility",
    "escalate_to_human",
    "search_policy_docs",
}


def is_duplicate_payment_complaint(ticket: dict[str, Any]) -> bool:
    """Return True when the ticket describes a duplicate-payment issue."""
    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}"
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in DUPLICATE_PAYMENT_PATTERNS
    )


PAYMENT_TRANSACTION_PATTERNS = (
    r"\bpayment\s+(?:transaction\s+)?disput(?:e|ed|es)\b",
    r"\b(?:incorrect|wrong|unexpected)\s+(?:payment\s+)?amount\s+charged\b",
    r"\bamount\s+(?:was\s+)?charged\s+(?:incorrectly|wrong)\b",
    r"\bfailed\s+payments?\b",
    r"\bunauthori[sz]ed\s+(?:charge|payment|transaction)\b",
)


def is_payment_transaction_issue(ticket: dict[str, Any]) -> bool:
    """Return True for payment disputes that available tools cannot inspect."""
    if is_duplicate_payment_complaint(ticket):
        return True

    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}"
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in PAYMENT_TRANSACTION_PATTERNS
    )


def execute_ticket_tool(
    function_name: str,
    arguments: dict[str, Any],
    ticket: dict[str, Any],
    human_escalations: list[dict[str, Any]] | None = None,
) -> tuple[Any, bool]:
    """Apply deterministic tool policy before executing a requested tool.

    Returns (tool_result, executed). A blocked request still receives a
    function response so the model can continue the conversation, but the
    underlying application tool is not run.
    """
    if function_name not in ALLOWED_TOOL_NAMES:
        return (
            {
                "error": "Tool is not available.",
                "tool_name": function_name,
            },
            False,
        )

    if function_name == "escalate_to_human":
        if human_escalations is None:
            human_escalations = []

        if human_escalations:
            return (
                {
                    "escalated": False,
                    "blocked": True,
                    "reason": "A human-review record already exists for this ticket.",
                    "message": "Only one escalation record is allowed per ticket.",
                },
                False,
            )

        escalation_result = execute_tool(function_name, arguments)

        if not escalation_result.get("escalated"):
            return escalation_result, False

        human_escalations.append(
            {
                "ticket_id": ticket.get("ticket_id", "UNKNOWN"),
                "reason": escalation_result["reason"],
                "status": escalation_result["status"],
                "simulated": True,
            }
        )

        return escalation_result, True

    if (
        function_name == "check_refund_eligibility"
        and is_duplicate_payment_complaint(ticket)
    ):
        return (
            {
                "skipped": True,
                "reason": (
                    "Refund eligibility checks apply only to explicit "
                    "product refund or return requests. This ticket is "
                    "about a possible duplicate payment, which the "
                    "available tools cannot verify. Do not infer payment "
                    "status from merchandise refund eligibility."
                ),
            },
            False,
        )

    return execute_tool(function_name, arguments), True


# ============================================================
# 15. MULTI-ROUND TICKET AGENT
# ============================================================

def run_ticket(
    ticket: dict[str, Any],
    client: genai.Client,
    request_fn: Any = None,
) -> dict[str, Any]:
    """
    Process a support ticket using a multi-round tool loop.

    request_fn is supplied for live execution.
    Local safety-cap tests can omit it.
    """

    ticket_id = ticket["ticket_id"]

    conversation = [

        types.Content(

            role="user",

            parts=[

                types.Part.from_text(
                    text=build_ticket_prompt(ticket)
                )

            ],

        )

    ]

    tools_called: list[str] = []
    tool_calls_blocked: list[str] = []
    human_escalations: list[dict[str, Any]] = []
    policy_required = requires_policy_retrieval(ticket)
    policy_search_attempted = False
    policy_retrievals: list[dict[str, Any]] = []

    category_result: str | None = None

    final_reply = ""

    rounds_used = 0

    safety_cap_reached = False

    print("\n" + "=" * 70)

    print("PROCESSING TICKET:", ticket_id)

    print("=" * 70)

    print("Subject:", ticket["subject"])
    print("Policy retrieval required:", policy_required)

    for round_number in range(
        1,
        MAX_TOOL_ROUNDS + 1,
    ):

        print(
            f"\n[AGENT ROUND {round_number}/"
            f"{MAX_TOOL_ROUNDS}]"
        )

        response = send_generation_request(

            client,

            request_fn,

            model=MODEL_NAME,

            contents=conversation,

            config=build_generation_config(),

        )

        function_calls = response.function_calls or []

        # ----------------------------------------------------
        # FINAL RESPONSE: NO MORE FUNCTION CALLS
        # ----------------------------------------------------

        if not function_calls:

            if policy_required and not policy_search_attempted:
                print(
                    "[POLICY GUARD] The model attempted to answer without "
                    "retrieving required policy evidence. Running the "
                    "registered retrieval tool before finalizing."
                )
                policy_query = build_policy_search_query(ticket)
                policy_result, policy_executed = execute_ticket_tool(
                    "search_policy_docs",
                    {"query": policy_query, "top_k": 3},
                    ticket,
                    human_escalations=human_escalations,
                )
                policy_search_attempted = True
                if policy_executed:
                    tools_called.append("search_policy_docs")
                else:
                    tool_calls_blocked.append("search_policy_docs")
                retrieval_record = summarize_policy_retrieval(
                    policy_query, policy_result
                )
                policy_retrievals.append(retrieval_record)

                conversation.append(
                    types.Content(
                        role="model",
                        parts=[types.Part.from_text(
                            text="I must verify policy evidence before drafting the final response."
                        )],
                    )
                )
                conversation.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_text(
                            text=build_policy_evidence_message(
                                ticket, retrieval_record
                            )
                        )],
                    )
                )
                final_response = send_generation_request(
                    client,
                    request_fn,
                    model=MODEL_NAME,
                    contents=conversation,
                    config=build_generation_config(disable_tools=True),
                )
                final_reply = (
                    final_response.text
                    or "I cannot confirm the requested policy from the available documents."
                )
            else:
                final_reply = (
                    response.text
                    or "The agent could not generate a final reply."
                )

            break

        if not response.candidates:

            raise RuntimeError(
                "Gemini returned no response candidates."
            )

        model_content = response.candidates[0].content

        if model_content is None:

            raise RuntimeError(
                "Gemini function-call content is missing."
            )

        # Preserve Gemini's original function-call message.
        conversation.append(model_content)

        response_parts = []

        rounds_used = round_number

        print(
            "Function calls in this round:",
            len(function_calls),
        )

        # ----------------------------------------------------
        # EXECUTE ALL REQUESTED TOOLS
        # ----------------------------------------------------

        for function_call in function_calls:

            function_name = function_call.name

            arguments = function_call.args or {}

            if not isinstance(arguments, dict):
                arguments = {}

            print("\n[TOOL CALL REQUEST]")

            print("Name:", function_name)

            print(
                "Arguments:",
                json.dumps(
                    arguments,
                    ensure_ascii=False,
                ),
            )

            if function_name == "search_policy_docs":
                policy_search_attempted = True

            tool_result, tool_executed = execute_ticket_tool(
                function_name,
                arguments,
                ticket,
                human_escalations=human_escalations,
            )

            if tool_executed:
                tools_called.append(function_name)
            else:
                tool_calls_blocked.append(function_name)
                print("[TOOL POLICY] Request blocked; tool was not executed.")

            print("[TOOL RESULT]")

            print(
                json.dumps(
                    tool_result,
                    indent=2,
                    ensure_ascii=False,
                )
            )

            if function_name == "search_policy_docs":
                policy_retrievals.append(
                    summarize_policy_retrieval(
                        str(arguments.get("query", "")),
                        tool_result,
                    )
                )

            if function_name == "classify_ticket_category":

                if isinstance(tool_result, str):

                    category_result = tool_result

            response_arguments = {

                "name": function_name,

                "response": {
                    "result": tool_result
                },

            }

            call_id = getattr(
                function_call,
                "id",
                None,
            )

            if call_id:
                response_arguments["id"] = call_id

            response_part = (
                types.Part.from_function_response(
                    **response_arguments
                )
            )

            response_parts.append(response_part)

        # If this ticket needs policy evidence and Gemini did not request
        # retrieval in this round, execute the same registered retrieval tool
        # as an application guard before drafting can continue.
        if policy_required and not policy_search_attempted:
            print("[POLICY GUARD] Retrieving required policy evidence.")
            policy_query = build_policy_search_query(ticket)
            policy_result, policy_executed = execute_ticket_tool(
                "search_policy_docs",
                {"query": policy_query, "top_k": 3},
                ticket,
                human_escalations=human_escalations,
            )
            policy_search_attempted = True
            if policy_executed:
                tools_called.append("search_policy_docs")
            else:
                tool_calls_blocked.append("search_policy_docs")
            retrieval_record = summarize_policy_retrieval(
                policy_query, policy_result
            )
            policy_retrievals.append(retrieval_record)
            response_parts.append(
                types.Part.from_text(
                    text=build_policy_evidence_message(
                        ticket, retrieval_record
                    )
                )
            )

        # ----------------------------------------------------
        # RETURN FUNCTION RESULTS TO GEMINI
        # ----------------------------------------------------

        conversation.append(
            types.Content(
                role="user",
                parts=response_parts,
            )
        )

        # FIVE-ROUND SAFETY CAP
        # ----------------------------------------------------

        if round_number == MAX_TOOL_ROUNDS:

            safety_cap_reached = True

            print("\n" + "!" * 70)

            print(
                "WARNING: MAXIMUM TOOL-CALL ROUNDS REACHED."
            )

            print(
                "No additional Python tools will be executed."
            )

            print("!" * 70)

            # One final model request, with all tools disabled.
            final_response = send_generation_request(

                client,

                request_fn,

                model=MODEL_NAME,

                contents=conversation,

                config=build_generation_config(
                    disable_tools=True
                ),

            )

            final_reply = (

                final_response.text

                or (
                    "The agent reached its safety limit. "
                    "Human review is required."
                )

            )

            break

    # ========================================================
    # 15. CATEGORY FALLBACK
    # ========================================================

    category_fallback_used = False

    if category_result is None:

        classification_text = (

            ticket["subject"]
            + " "
            + ticket["body"]

        )

        category_result = classify_ticket_category(
            classification_text
        )

        category_fallback_used = True

        print(
            "\nWARNING: Local category fallback was used."
        )

    # ========================================================
    # 16. FINAL RESULT
    # ========================================================

    # Separate retrieved candidates from the sources actually cited inline.
    # A top-k retrieval can contain related-but-unused chunks; do not report
    # those as sources used in the final customer response.
    retrieved_policy_citations = collect_policy_citations(policy_retrievals)
    final_reply = guard_unverified_technical_reply(
        final_reply, ticket, category_result
    )
    final_reply = strip_generated_policy_sources_footer(final_reply)

    successful_policy_retrievals = [
        item for item in policy_retrievals if item.get("found")
    ]
    policy_retrieval_errors = [
        item for item in policy_retrievals if item.get("error")
    ]

    policy_citations = extract_cited_policy_citations(
        final_reply,
        policy_retrievals,
    )

    # If retrieval found evidence but Gemini omitted its exact inline citation,
    # make one constrained repair request. The repair is accepted only when it
    # cites an exact source/chunk pair returned by this ticket's retrieval.
    if (
        policy_required
        and successful_policy_retrievals
        and not policy_citations
        and not is_explicit_policy_decline(final_reply)
    ):
        print(
            "[POLICY CITATION REPAIR] Retrieved evidence exists, "
            "but the draft contains no verified inline citation."
        )
        final_reply, _repair_succeeded = repair_missing_policy_citations(
            ticket,
            final_reply,
            policy_retrievals,
            client,
            request_fn=request_fn,
        )
        final_reply = strip_generated_policy_sources_footer(final_reply)
        policy_citations = extract_cited_policy_citations(
            final_reply,
            policy_retrievals,
        )

    # If policy retrieval found no usable evidence, never keep an affirmative
    # policy claim. Replace it with a transparent decline instead.
    if (
        policy_required
        and not successful_policy_retrievals
        and not is_explicit_policy_decline(final_reply)
    ):
        print(
            "[POLICY GUARD] No successful policy evidence was available. "
            "Replacing the draft with a safe policy decline."
        )
        final_reply = build_safe_policy_decline_reply(ticket)

    # The escalation tool only records a simulated local review event. Apply
    # its disclosure after citation repair so the disclosure is not lost.
    final_reply = enforce_simulated_escalation_disclosure(
        final_reply, human_escalations
    )
    final_reply = strip_generated_policy_sources_footer(final_reply)
    policy_citations = extract_cited_policy_citations(
        final_reply,
        policy_retrievals,
    )

    # A policy-required response passes only when it either cites a verified
    # retrieved chunk, or explicitly declines to confirm unsupported policy.
    # In particular, an empty retrieval is not itself a successful validation.
    citation_validation_passed = (
        not policy_required
        or (
            policy_search_attempted
            and not policy_retrieval_errors
            and (
                bool(policy_citations)
                or is_explicit_policy_decline(final_reply)
            )
        )
    )
    uncited_retrieved_policy_citations = [
        citation
        for citation in retrieved_policy_citations
        if (citation["source"], citation["chunk_id"])
        not in {
            (used["source"], used["chunk_id"])
            for used in policy_citations
        }
    ]
    final_reply = add_policy_sources_to_reply(final_reply, policy_citations)

    result = {

        "ticket_id": ticket_id,

        "category": category_result,

        "tools_called": tools_called,

        "tool_calls_blocked": tool_calls_blocked,

        "human_escalations": human_escalations,

        "policy_retrieval_required": policy_required,

        "policy_retrieval_attempted": policy_search_attempted,

        "policy_retrievals": policy_retrievals,

        # All top-k chunks returned by retrieval, whether cited or not.
        "retrieved_policy_citations": retrieved_policy_citations,

        # Only retrieved chunks explicitly cited in the final reply body.
        "policy_citations": policy_citations,

        "uncited_retrieved_policy_citations": uncited_retrieved_policy_citations,

        "policy_citation_validation_passed": citation_validation_passed,

        "tool_rounds": rounds_used,

        "safety_cap_reached": safety_cap_reached,

        "category_fallback_used": category_fallback_used,

        "draft_reply": final_reply,

    }

    print("\n" + "-" * 70)

    print("TICKET TRIAGE RESULT")

    print("-" * 70)

    print("Ticket ID:", ticket_id)

    print("Category:", category_result)

    print(
        "Tools called:",
        ", ".join(tools_called)
        if tools_called
        else "None",
    )

    if tool_calls_blocked:
        print("Blocked tool requests:", ", ".join(tool_calls_blocked))

    print("Human escalations recorded:", len(human_escalations))
    for escalation in human_escalations:
        print("Escalation reason:", escalation["reason"])

    print("Tool-calling rounds:", rounds_used)

    print("Safety cap reached:", safety_cap_reached)
    print("Policy retrieval required:", policy_required)
    print("Policy retrieval attempted:", policy_search_attempted)
    print("Retrieved policy chunks:", len(retrieved_policy_citations))
    print("Policy citations actually used:", len(policy_citations))
    if not citation_validation_passed:
        print(
            "[POLICY CITATION WARNING] Retrieved policy evidence was available, "
            "but the final reply did not cite a verified chunk. Review this "
            "draft before using it."
        )
    if policy_citations:
        print("Policy citations:")
        for citation in policy_citations:
            print(" -", citation["source"], citation["chunk_id"])
    if uncited_retrieved_policy_citations:
        print("Retrieved but not cited:")
        for citation in uncited_retrieved_policy_citations:
            print(" -", citation["source"], citation["chunk_id"])

    print("\nDRAFT CUSTOMER REPLY:")

    print(final_reply)

    print("\n" + "=" * 70)

    return result


# ============================================================
# 17. PROCESS TICKETS WITH INCREMENTAL SAVING
# ============================================================

def process_tickets(
    tickets_to_process: list[dict[str, Any]],
    all_tickets: list[dict[str, Any]],
    client: genai.Client,
    previous_results: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Process selected tickets sequentially.

    Previously successful results are preserved.
    Each new result is saved immediately.
    """

    result_map = {

        result["ticket_id"]: result

        for result in (previous_results or [])

        if isinstance(result, dict)
        and "ticket_id" in result

    }

    for ticket in tickets_to_process:

        ticket_id = ticket["ticket_id"]

        try:

            result = run_ticket(

                ticket,

                client,

                request_fn=generate_content_with_retry,

            )

        except Exception as error:

            print("\nTICKET PROCESSING ERROR")

            print("Ticket:", ticket_id)

            print("Type:", type(error).__name__)

            print("Details:", error)

            result = {

                "ticket_id": ticket_id,

                "category": "unprocessed",

                "tools_called": [],

                "tool_calls_blocked": [],

                "human_escalations": [],
                "policy_retrieval_required": requires_policy_retrieval(ticket),
                "policy_retrieval_attempted": False,
                "policy_retrievals": [],
                "retrieved_policy_citations": [],
                "policy_citations": [],
                "uncited_retrieved_policy_citations": [],
                "policy_citation_validation_passed": not requires_policy_retrieval(ticket),

                "tool_rounds": 0,

                "safety_cap_reached": False,

                "category_fallback_used": False,

                "draft_reply": (
                    "Ticket processing could not be completed. "
                    "Human review is required."
                ),

                "error": (
                    f"{type(error).__name__}: {error}"
                ),

            }

        result_map[ticket_id] = result

        ordered_results = [

            result_map[ticket["ticket_id"]]

            for ticket in all_tickets

            if ticket["ticket_id"] in result_map

        ]

        # Save after every ticket, including failed attempts.
        save_results(ordered_results)

        print(
            "\nSaved progress:",
            len(ordered_results),
            "/",
            len(all_tickets),
            "ticket results.",
        )

    return [

        result_map[ticket["ticket_id"]]

        for ticket in all_tickets

        if ticket["ticket_id"] in result_map

    ]


# ============================================================
# 18. BATCH SUMMARY
# ============================================================

def print_summary(
    results: list[dict[str, Any]],
) -> None:
    """Display the final ticket processing summary."""

    successful = 0

    failed = 0

    safety_warnings = 0
    human_escalation_records = [
        (result.get("ticket_id", "UNKNOWN"), escalation)
        for result in results
        for escalation in result.get("human_escalations", [])
    ]

    print("\n" + "=" * 70)

    print("TICKETPILOT - BATCH TRIAGE SUMMARY")

    print("=" * 70)

    for result in results:

        is_failed = (
            "error" in result
            or result.get("category") == "unprocessed"
        )

        if is_failed:
            failed += 1
        else:
            successful += 1

        if result.get("safety_cap_reached"):
            safety_warnings += 1

        print(
            f"\n{result['ticket_id']} | "
            f"Category: {result['category']}"
        )

        print(
            "Tools:",
            ", ".join(result.get("tools_called", []))
            or "None",
        )

        if result.get("tool_calls_blocked"):
            print(
                "Blocked tool requests:",
                ", ".join(result["tool_calls_blocked"]),
            )

        print(
            "Status:",
            "Processing failed" if is_failed else "Processed",
        )

        if result.get("safety_cap_reached"):
            print("Warning: Safety cap reached.")

        if result.get("category_fallback_used"):
            print("Warning: Local category fallback used.")

    print("\n" + "=" * 70)

    print("Successfully processed:", successful)

    print("Failed:", failed)

    print("Safety cap warnings:", safety_warnings)

    print("Human escalations recorded:", len(human_escalation_records))

    policy_required_count = sum(
        1 for result in results if result.get("policy_retrieval_required")
    )
    policy_attempted_count = sum(
        1 for result in results if result.get("policy_retrieval_attempted")
    )
    policy_citation_count = sum(
        len(result.get("policy_citations", [])) for result in results
    )
    retrieved_policy_chunk_count = sum(
        len(result.get("retrieved_policy_citations", [])) for result in results
    )
    citation_validation_failures = sum(
        1
        for result in results
        if result.get("policy_retrieval_required")
        and not result.get("policy_citation_validation_passed", True)
    )
    print("Tickets requiring policy retrieval:", policy_required_count)
    print("Tickets with policy retrieval attempted:", policy_attempted_count)
    print("Retrieved policy chunks:", retrieved_policy_chunk_count)
    print("Policy citations actually used:", policy_citation_count)
    print("Policy citation validation failures:", citation_validation_failures)

    if human_escalation_records:
        ticket_ids = sorted({ticket_id for ticket_id, _ in human_escalation_records})
        print("Escalated ticket IDs:", ", ".join(ticket_ids))
        for ticket_id, escalation in human_escalation_records:
            print(f"  {ticket_id}: {escalation.get('reason', 'No reason recorded')}")

    print("Total tickets:", len(results))

    print("=" * 70)


# ============================================================
# 19. MAIN APPLICATION
# ============================================================

def parse_ticket_ids(value: str) -> list[str]:
    """Parse a comma-separated list of ticket IDs without duplicates."""
    if not isinstance(value, str):
        raise ValueError("Ticket IDs must be supplied as a comma-separated string.")

    parsed = []
    seen = set()
    for raw_item in value.split(","):
        ticket_id = raw_item.strip().upper()
        if not ticket_id:
            continue
        if ticket_id not in seen:
            seen.add(ticket_id)
            parsed.append(ticket_id)

    if not parsed:
        raise ValueError("Provide at least one non-empty ticket ID.")

    return parsed


def main() -> int:

    parser = argparse.ArgumentParser(

        description=(
            "TicketPilot - Multi-Tool Support Ticket Triage Agent"
        )

    )

    parser.add_argument(

        "--ticket-id",

        type=str,

        help="Process one specified ticket.",

    )

    parser.add_argument(
        "--ticket-ids",
        type=str,
        help=(
            "Process a comma-separated list of ticket IDs and preserve "
            "all other saved ticket results."
        ),
    )

    parser.add_argument(

        "--limit",

        type=int,

        help="Process only the first N tickets.",

    )

    parser.add_argument(

        "--retry-failed",

        action="store_true",

        help=(
            "Retry only previously failed tickets "
            "and preserve successful results."
        ),

    )

    parser.add_argument(

        "--validate-only",

        action="store_true",

        help="Validate the local dataset without API calls.",

    )

    args = parser.parse_args()

    if args.retry_failed and (
        args.ticket_id or args.ticket_ids or args.limit is not None
    ):
        parser.error(
            "--retry-failed cannot be combined with ticket selection options."
        )

    if args.ticket_id and args.ticket_ids:
        parser.error("Use either --ticket-id or --ticket-ids, not both.")

    if args.limit is not None and (args.ticket_id or args.ticket_ids):
        parser.error("--limit cannot be combined with ticket ID selection.")

    try:

        all_tickets = load_tickets()

        print("Ticket dataset validated.")

        print("Total tickets:", len(all_tickets))

        if args.validate_only:

            print(
                "Local validation completed. "
                "No Gemini API request made."
            )

            return 0

        previous_results = []

        if args.retry_failed:

            previous_results = load_existing_results()

            failed_ids = {

                result["ticket_id"]

                for result in previous_results

                if (
                    "error" in result
                    or result.get("category") == "unprocessed"
                )

            }

            tickets_to_process = [

                ticket

                for ticket in all_tickets

                if ticket["ticket_id"] in failed_ids

            ]

            if not tickets_to_process:

                print("\nNo failed tickets found.")

                print("All previously recorded tickets are successful.")

                return 0

            print("\nFAILED-TICKET RECOVERY MODE")

            print(
                "Previously successful tickets will be preserved."
            )

            print(
                "Failed tickets to retry:",
                len(tickets_to_process),
            )

        elif args.ticket_ids:

            requested_ids = parse_ticket_ids(args.ticket_ids)
            available_ids = {ticket["ticket_id"] for ticket in all_tickets}
            unknown_ids = [
                ticket_id
                for ticket_id in requested_ids
                if ticket_id not in available_ids
            ]

            if unknown_ids:
                print(
                    "ERROR: Unknown ticket ID(s):",
                    ", ".join(unknown_ids),
                )
                return 1

            requested_set = set(requested_ids)
            tickets_to_process = [
                ticket
                for ticket in all_tickets
                if ticket["ticket_id"] in requested_set
            ]
            previous_results = load_existing_results()

            print("\nSELECTED-TICKET MODE")
            print("Previously saved results will be preserved.")
            print(
                "Selected ticket IDs:",
                ", ".join(ticket["ticket_id"] for ticket in tickets_to_process),
            )

        elif args.ticket_id:

            tickets_to_process = [

                ticket

                for ticket in all_tickets

                if ticket["ticket_id"] == args.ticket_id

            ]

            if not tickets_to_process:

                print(
                    "ERROR: Ticket ID not found:",
                    args.ticket_id,
                )

                return 1

            previous_results = load_existing_results()

        elif args.limit is not None:

            if args.limit < 1:

                print(
                    "ERROR: --limit must be at least 1."
                )

                return 1

            tickets_to_process = all_tickets[:args.limit]

            previous_results = load_existing_results()

        else:

            tickets_to_process = all_tickets

            # A full run starts a fresh result set.
            previous_results = []

        print("\nTicketPilot Multi-Tool Agent")

        print("Model:", MODEL_NAME)

        print(
            "Maximum tool-calling rounds:",
            MAX_TOOL_ROUNDS,
        )

        print(
            "Request interval:",
            MIN_REQUEST_INTERVAL_SECONDS,
            "seconds",
        )

        print(
            "Tickets selected:",
            len(tickets_to_process),
        )

        client = create_client()

        try:

            results = process_tickets(

                tickets_to_process,

                all_tickets,

                client,

                previous_results=previous_results,

            )

        finally:

            client.close()

        print_summary(results)

        print(
            "\nResults saved to:",
            RESULTS_FILE.name,
        )

        if args.retry_failed:

            remaining_failures = [

                result

                for result in results

                if (
                    "error" in result
                    or result.get("category") == "unprocessed"
                )

            ]

            if remaining_failures:

                print(
                    "\nSome tickets remain unsuccessful. "
                    "Inspect their error details before retrying again."
                )

            else:

                print(
                    "\nSUCCESS: All previously failed tickets "
                    "have now been processed."
                )

        return 0

    except Exception as error:

        print("\nAPPLICATION ERROR")

        print("Type:", type(error).__name__)

        print("Details:", error)

        return 1


# ============================================================
# 20. APPLICATION ENTRY POINT
# ============================================================

if __name__ == "__main__":

    sys.exit(main())
