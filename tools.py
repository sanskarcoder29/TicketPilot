"""
TicketPilot - Multi-Tool Support Agent

Application tools:
1. lookup_order_status
2. classify_ticket_category
3. check_refund_eligibility
4. escalate_to_human
"""

from typing import Any

from main import lookup_order_status
from escalation import escalate_to_human


# ============================================================
# 1. TICKET CATEGORY CLASSIFICATION
# ============================================================

def classify_ticket_category(text: str) -> str:
    """Classify a support ticket using keyword-based scoring."""

    if not isinstance(text, str) or not text.strip():
        return "other"

    normalized_text = text.lower()
    keywords = {
        "billing": [
            "refund", "billing", "charged", "charge",
            "payment", "paid", "deducted", "invoice",
            "transaction", "overcharged", "double charge",
        ],
        "shipping": [
            "shipping", "shipment", "delivery",
            "delivered", "shipped", "tracking",
            "package", "parcel", "courier",
            "delayed", "delay", "address",
            "damaged", "broken", "missing package",
        ],
        "bug": [
            "crash", "crashes", "error", "bug",
            "login", "log in", "password",
            "reset link", "cannot access",
            "can't access", "unable to access",
            "application", "app", "not working",
            "doesn't work", "technical",
        ],
    }

    scores = {}
    for category, terms in keywords.items():
        scores[category] = sum(
            1 for term in terms if term in normalized_text
        )

    highest_score = max(scores.values())
    if highest_score == 0:
        return "other"

    priority = ["billing", "shipping", "bug"]
    for category in priority:
        if scores[category] == highest_score:
            return category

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
            "error": (
                f"Invalid arguments provided for {function_name}."
            )
        }
