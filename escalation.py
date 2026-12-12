"""TicketPilot simulated human-escalation tool.

This module records an escalation request in the ticket result. It does not
send email, create an external support ticket, or notify a real person.
"""

from __future__ import annotations

from typing import Any

MAX_ESCALATION_REASON_LENGTH = 500


def escalate_to_human(reason: str) -> dict[str, Any]:
    """Validate and return a simulated human-review request.

    The agent stores successful records in ``triage_results.json``. This
    function intentionally performs no network or notification action.
    """
    if not isinstance(reason, str):
        return {
            "escalated": False,
            "error": "Escalation reason must be a string.",
        }

    normalized_reason = " ".join(reason.split())

    if not normalized_reason:
        return {
            "escalated": False,
            "error": "A non-empty escalation reason is required.",
        }

    if len(normalized_reason) > MAX_ESCALATION_REASON_LENGTH:
        return {
            "escalated": False,
            "error": (
                "Escalation reason must be no longer than "
                f"{MAX_ESCALATION_REASON_LENGTH} characters."
            ),
        }

    return {
        "escalated": True,
        "status": "recorded_for_human_review",
        "reason": normalized_reason,
        "simulated": True,
        "message": (
            "A simulated human-review record has been created in "
            "TicketPilot results. No real human was contacted or notified."
        ),
    }
