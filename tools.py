"""
TicketPilot - Multi-Tool Support Agent

Application tools:
1. lookup_order_status
2. classify_ticket_category
3. check_refund_eligibility
4. escalate_to_human
5. search_policy_docs
"""

import re

from typing import Any

from main import lookup_order_status
from escalation import escalate_to_human
from rag import search_policy_docs


# ============================================================
# 1. TICKET CATEGORY CLASSIFICATION
# ============================================================

def classify_ticket_category(text: str) -> str:
    """Classify by the customer's primary requested resolution.

    Explicit refund/payment intent takes precedence over shipping facts.
    Technical faults take precedence over incidental delivery vocabulary.
    This deterministic priority prevents mixed tickets from being assigned
    to shipping merely because they mention shipped/delivered orders.
    """
    if not isinstance(text, str) or not text.strip():
        return "other"

    normalized_text = text.lower()

    billing_patterns = (
        r"\brefunds?\b",
        r"\bmoney\s+back\b",
        r"\breimbursement\b",
        r"\bbilling\b",
        r"\bpayments?\b",
        r"\bpaid\b",
        r"\bcharged?\b",
        r"\bcharges?\b",
        r"\bdeducted\b",
        r"\btransactions?\b",
        r"\binvoice\b",
        r"\bovercharged\b",
        r"\bduplicate\s+(?:charge|payment|transaction)\b",
        r"\bcharged\s+(?:twice|two\s+times)\b",
        r"\bpayment\s+(?:failed|failure|dispute)\b",
    )
    if any(re.search(pattern, normalized_text) for pattern in billing_patterns):
        return "billing"

    bug_patterns = (
        r"\bcrash(?:es|ed|ing)?\b",
        r"\berrors?\b",
        r"\bbugs?\b",
        r"\blog\s*in\b",
        r"\bpassword\b",
        r"\breset\s+link\b",
        r"\bcannot\s+access\b",
        r"\bcan['’]?t\s+access\b",
        r"\bunable\s+to\s+access\b",
        r"\bapplication\b",
        r"\bapp\b",
        r"\bnot\s+working\b",
        r"\bdoesn['’]?t\s+work\b",
        r"\btechnical\b",
        r"\bsoftware\b",
    )
    if any(re.search(pattern, normalized_text) for pattern in bug_patterns):
        return "bug"

    shipping_patterns = (
        r"\bshipping\b",
        r"\bshipment\b",
        r"\bdelivery\b",
        r"\bdelivered\b",
        r"\bshipped\b",
        r"\btracking\b",
        r"\bpackage\b",
        r"\bparcel\b",
        r"\bcourier\b",
        r"\bdelayed?\b",
        r"\baddress\b",
        r"\bdamaged\b",
        r"\bbroken\b",
        r"\bmissing\s+package\b",
    )
    if any(re.search(pattern, normalized_text) for pattern in shipping_patterns):
        return "shipping"

    return "other"


# ============================================================
# 2. REFUND ELIGIBILITY CHECK
# ============================================================

def check_refund_eligibility(
    order_id: str,
) -> dict[str, Any]:
    """Check simulated refund-review eligibility.

    Delivered and cancelled orders qualify for refund review.
    Other statuses do not qualify under these demo rules.
    This function does not process actual refunds.
    """
    if not isinstance(order_id, str) or not order_id.strip():
        return {
            "found": False,
            "eligible": False,
            "message": "A valid order ID is required.",
        }

    normalized_id = order_id.strip().upper()
    order_result = lookup_order_status(normalized_id)

    if not order_result.get("found"):
        return {
            "found": False,
            "eligible": False,
            "order_id": normalized_id,
            "message": (
                "Order not found. Refund eligibility "
                "cannot be checked."
            ),
        }

    order = order_result["order"]
    status = order["status"]
    eligible_statuses = {"Delivered", "Cancelled"}
    eligible = status in eligible_statuses

    if eligible:
        reason = (
            f"The order is marked {status} and qualifies "
            "for refund review under the simulated rules."
        )
    else:
        reason = (
            f"The order is currently marked {status}. "
            "It does not qualify for refund review under "
            "the simulated rules."
        )

    return {
        "found": True,
        "eligible": eligible,
        "order_id": normalized_id,
        "product": order["item"],
        "order_status": status,
        "reason": reason,
        "disclaimer": (
            "This is a simulated eligibility check. "
            "It does not approve or process an actual refund."
        ),
    }


# ============================================================
# 3. TOOL REGISTRY
# ============================================================

TOOL_FUNCTIONS = {
    "lookup_order_status": lookup_order_status,
    "classify_ticket_category": classify_ticket_category,
    "check_refund_eligibility": check_refund_eligibility,
    "escalate_to_human": escalate_to_human,
    "search_policy_docs": search_policy_docs,
}


# ============================================================
# 4. TOOL EXECUTION DISPATCHER
# ============================================================

def execute_tool(
    function_name: str,
    arguments: dict[str, Any],
) -> Any:
    """Execute a registered Python tool safely."""

    if function_name not in TOOL_FUNCTIONS:
        return {
            "error": f"Unsupported tool: {function_name}"
        }

    if not isinstance(arguments, dict):
        return {
            "error": "Tool arguments must be a dictionary."
        }

    function = TOOL_FUNCTIONS[function_name]
    try:
        return function(**arguments)
    except TypeError:
        return {
            "error": f"Invalid arguments provided for {function_name}.",
            "tool_name": function_name,
        }
    except Exception as error:
        # Return retrieval/API failures as structured tool results so one
        # failed policy search does not crash the entire batch.
        return {
            "error": f"{type(error).__name__}: {error}",
            "tool_name": function_name,
        }
