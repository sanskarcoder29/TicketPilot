
"""Local tests for TicketPilot human escalation.

Uses a scripted fake Gemini client. The final response explicitly
declines unsupported policy claims, so this test isolates escalation
and duplicate-blocking behavior from citation-repair testing.
"""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

from google.genai import types

from agent import build_tool, print_summary, run_ticket
from escalation import escalate_to_human


class FakeGeminiModels:
    """Return one tool-call turn followed by a policy-safe final reply."""

    def __init__(self, function_calls):
        self.function_calls = function_calls
        self.request_count = 0

    def generate_content(self, *, model, contents, config):
        self.request_count += 1

        if self.request_count == 1:
            model_parts = [
                types.Part.from_function_call(
                    name=call.name,
                    args=call.args,
                )
                for call in self.function_calls
            ]

            model_content = types.Content(
                role="model",
                parts=model_parts,
            )

            return SimpleNamespace(
                function_calls=self.function_calls,
                candidates=[
                    SimpleNamespace(content=model_content)
                ],
                text=None,
            )

        return SimpleNamespace(
            function_calls=[],
            candidates=[],
            text=(
                "This request has been flagged for human review. "
                "The available policy documents do not cover "
                "verification of payment transactions, so I cannot "
                "confirm whether a duplicate charge occurred. "
                "No real human was contacted or notified."
            ),
        )


class FakeGeminiClient:
    def __init__(self, function_calls):
        self.models = FakeGeminiModels(function_calls)


def make_call(name: str, args: dict, call_id: str):
    return SimpleNamespace(
        name=name,
        args=args,
        id=call_id,
    )


def test_escalation_tool_registration():
    tool = build_tool()
    declarations = tool.function_declarations

    names = {
        declaration.name
        for declaration in declarations
    }

    assert "escalate_to_human" in names
    assert "search_policy_docs" in names
    assert len(names) == 5


def test_escalation_reason_validation():
    assert escalate_to_human("")["escalated"] is False
    assert escalate_to_human("   ")["escalated"] is False
    assert escalate_to_human(None)["escalated"] is False

    valid = escalate_to_human(
        "Payment transaction needs billing review."
    )

    assert valid["escalated"] is True
    assert valid["status"] == "recorded_for_human_review"
    assert valid["simulated"] is True
    assert "No real human was contacted" in valid["message"]


def test_agent_records_escalation_and_blocks_duplicate():
    calls = [
        make_call(
            "classify_ticket_category",
            {
                "text": (
                    "Customer reports an unknown payment issue."
                )
            },
            "call-classify",
        ),
        make_call(
            "escalate_to_human",
            {
                "reason": (
                    "A possible duplicate payment needs "
                    "secure billing review."
                )
            },
            "call-escalate-1",
        ),
        make_call(
            "escalate_to_human",
            {
                "reason": (
                    "Duplicate escalation request "
                    "should be blocked."
                )
            },
            "call-escalate-2",
        ),
    ]

    ticket = {
        "ticket_id": "TKT-ESC-TEST",
        "subject": "Charged twice for one purchase",
        "body": "I can see two charges for a single purchase.",
        "customer_email": "demo@example.test",
        "order_id": None,
    }

    fake_client = FakeGeminiClient(calls)

    captured = StringIO()

    with redirect_stdout(captured):
        result = run_ticket(ticket, fake_client)

    # Initial function-call request plus one final-response request.
    assert fake_client.models.request_count == 2

    assert result["category"] == "billing"

    assert (
        result["tools_called"].count("escalate_to_human")
        == 1
    )

    assert (
        result["tool_calls_blocked"].count("escalate_to_human")
        == 1
    )

    assert len(result["human_escalations"]) == 1

    assert (
        result["human_escalations"][0]["ticket_id"]
        == "TKT-ESC-TEST"
    )

    assert (
        result["human_escalations"][0]["simulated"]
        is True
    )

    summary_output = StringIO()

    with redirect_stdout(summary_output):
        print_summary([result])

    summary = summary_output.getvalue()

    assert "Human escalations recorded: 1" in summary
    assert "TKT-ESC-TEST" in summary


def main() -> int:
    tests = [
        (
            "Tool is registered with Gemini",
            test_escalation_tool_registration,
        ),
        (
            "Escalation reason validation",
            test_escalation_reason_validation,
        ),
        (
            "Agent records one escalation and blocks duplicates",
            test_agent_records_escalation_and_blocks_duplicate,
        ),
    ]

    print("TICKETPILOT - HUMAN ESCALATION TESTS")
    print("=" * 65)

    passed = 0

    for description, test in tests:
        try:
            test()

        except Exception as error:
            print("[FAIL]", description)
            print("      ", type(error).__name__, str(error))

        else:
            print("[PASS]", description)
            passed += 1

    print("=" * 65)
    print(f"RESULT: {passed}/{len(tests)} TESTS PASSED")

    if passed == len(tests):
        print(
            "SUCCESS: Human escalation behaviour verified locally."
        )
        return 0

    print(
        "FAILURE: Review the human-escalation implementation."
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
