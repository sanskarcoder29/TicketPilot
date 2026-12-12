
"""
TicketPilot - Multi-Tool Support Ticket Triage Agent

Features:
- Four application-defined Python tools, including human escalation.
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
    or assign a real human agent. Never claim a real person
    has been notified or that external action has occurred.

15. Do not call the same tool repeatedly when its result
    already provides the required information.

16. Use tool outputs as the source of factual information.

17. The final answer must be a short, polite,
    professional customer-facing draft.

18. Do not expose internal tool names or implementation
    details in the customer-facing reply.

19. If information is missing or a tool fails,
    communicate the limitation honestly.
"""


# ============================================================
# 4. FUNCTION DECLARATIONS
# ============================================================

def build_tool() -> types.Tool:
    """Declare the four TicketPilot application tools."""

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

    return types.Tool(

        function_declarations=[
            order_lookup,
            ticket_classifier,
            refund_checker,
            human_escalation,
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
    """Build the customer-support ticket request."""

    ticket_json = json.dumps(
        ticket,
        indent=2,
        ensure_ascii=False,
    )

    return (
        "Process the following customer support ticket.\n\n"
        f"{ticket_json}\n\n"
        "Important execution requirements:\n"
        "- Always classify the ticket.\n"
        "- If a clear order_id is provided, retrieve its order details.\n"
        "- Use check_refund_eligibility only for explicit product "
        "refund or return requests.\n"
        "- NEVER use check_refund_eligibility for duplicate charges, "
        "unauthorized charges, failed payments, or payment disputes.\n"
        "- For duplicate-payment complaints, explain that the available "
        "tools cannot verify payment transactions and create a human-review "
        "record with escalate_to_human.\n"
        "- For conflicting order IDs or other unresolved critical facts, "
        "request clarification and create a human-review record when needed.\n"
        "- Do not escalate routine issues that the tools can resolve.\n"
        "- The escalation is simulated and does not notify a real person.\n"
        "- Use actual tool results in your final reply.\n"
        "- Never claim that an external action was performed "
        "unless a tool actually performed it.\n"
        "- Return a short, professional customer-facing reply."
    )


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

ALLOWED_TOOL_NAMES = {
    "lookup_order_status",
    "classify_ticket_category",
    "check_refund_eligibility",
    "escalate_to_human",
}


def is_duplicate_payment_complaint(ticket: dict[str, Any]) -> bool:
    """Return True when the ticket describes a duplicate-payment issue."""
    text = f"{ticket.get('subject', '')} {ticket.get('body', '')}"
    return any(
        re.search(pattern, text, flags=re.IGNORECASE)
        for pattern in DUPLICATE_PAYMENT_PATTERNS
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

    category_result: str | None = None

    final_reply = ""

    rounds_used = 0

    safety_cap_reached = False

    print("\n" + "=" * 70)

    print("PROCESSING TICKET:", ticket_id)

    print("=" * 70)

    print("Subject:", ticket["subject"])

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

    result = {

        "ticket_id": ticket_id,

        "category": category_result,

        "tools_called": tools_called,

        "tool_calls_blocked": tool_calls_blocked,

        "human_escalations": human_escalations,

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
        args.ticket_id or args.limit
    ):

        parser.error(
            "--retry-failed cannot be combined with "
            "--ticket-id or --limit."
        )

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
