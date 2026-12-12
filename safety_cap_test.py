
"""
TicketPilot - Safety Cap Verification

Simulates a confused AI agent that repeatedly requests
the same Python tool.

Verifies that:
1. Exactly five tool-calling rounds are executed.
2. No sixth tool execution takes place.
3. A safety warning is displayed.
4. The agent generates a final response without tools.

This test does not call the Gemini API.
"""

from contextlib import redirect_stdout
from io import StringIO
from types import SimpleNamespace

from google.genai import types

from agent import MAX_TOOL_ROUNDS, run_ticket


# ============================================================
# 1. FAKE GEMINI MODEL
# ============================================================

class FakeGeminiModels:

    def __init__(self):

        self.request_count = 0
        self.tool_call_count = 0
        self.final_response_count = 0

    def generate_content(
        self,
        *,
        model,
        contents,
        config,
    ):

        self.request_count += 1

        # Simulate repeated tool calls for five rounds.
        if self.tool_call_count < MAX_TOOL_ROUNDS:

            self.tool_call_count += 1

            function_name = "classify_ticket_category"

            arguments = {
                "text": "This is a deliberately confusing test ticket."
            }

            print_call = f"Simulated tool request {self.tool_call_count}"

            # Create a realistic Gemini function-call response.
            function_call_part = types.Part.from_function_call(
                name=function_name,
                args=arguments,
            )

            model_content = types.Content(
                role="model",
                parts=[function_call_part],
            )

            print(print_call)

            return SimpleNamespace(

                function_calls=[

                    SimpleNamespace(
                        name=function_name,
                        args=arguments,
                        id=None,
                    )

                ],

                candidates=[
                    SimpleNamespace(
                        content=model_content
                    )
                ],

                text=None,

            )

        # After five rounds, return a final response.
        self.final_response_count += 1

        return SimpleNamespace(

            function_calls=[],

            candidates=[],

            text=(
                "Safety limit reached. "
                "This ticket requires human review."
            ),

        )


# ============================================================
# 2. FAKE GEMINI CLIENT
# ============================================================

class FakeGeminiClient:

    def __init__(self):

        self.models = FakeGeminiModels()


# ============================================================
# 3. SAFETY CAP TEST
# ============================================================

def test_safety_cap():

    print("=" * 65)

    print("TICKETPILOT - SAFETY CAP TEST")

    print("=" * 65)

    ticket = {

        "ticket_id": "TKT-TEST-CAP",

        "subject": "Deliberately confusing support request",

        "body": (
            "I have a confusing problem. "
            "Please investigate this request repeatedly."
        ),

        "customer_email": "safety.test@example.test",

        "order_id": None,

    }

    fake_client = FakeGeminiClient()

    captured_output = StringIO()

    # Capture the agent's logs for verification.
    with redirect_stdout(captured_output):

        result = run_ticket(
            ticket,
            fake_client,
        )

    output = captured_output.getvalue()

    # ========================================================
    # 4. VERIFY RESULTS
    # ========================================================

    print("\nVERIFYING SAFETY CAP BEHAVIOUR...")

    checks = [

        (
            result["safety_cap_reached"] is True,
            "Safety cap was reached",
        ),

        (
            result["tool_rounds"] == MAX_TOOL_ROUNDS,
            "Exactly five tool-calling rounds executed",
        ),

        (
            len(result["tools_called"]) == MAX_TOOL_ROUNDS,
            "Exactly five Python tool executions",
        ),

        (
            fake_client.models.tool_call_count
            == MAX_TOOL_ROUNDS,
            "No sixth tool call was executed",
        ),

        (
            fake_client.models.final_response_count == 1,
            "One final response generated without tools",
        ),

        (
            fake_client.models.request_count
            == MAX_TOOL_ROUNDS + 1,
            "Five tool requests and one finalization request",
        ),

        (
            "MAXIMUM TOOL-CALL ROUNDS REACHED" in output,
            "Safety warning logged",
        ),

        (
            "Safety limit reached" in result["draft_reply"],
            "Human-review response generated",
        ),

    ]

    passed = 0

    for successful, description in checks:

        if successful:

            print("[PASS]", description)

            passed += 1

        else:

            print("[FAIL]", description)

    print("\n" + "=" * 65)

    print(f"RESULT: {passed}/{len(checks)} CHECKS PASSED")

    print("=" * 65)

    if passed == len(checks):

        print(
            "SUCCESS: TicketPilot safety cap verified!"
        )

        return 0

    print(
        "FAILURE: Review the safety-cap implementation."
    )

    return 1


# ============================================================
# 5. TEST ENTRY POINT
# ============================================================

if __name__ == "__main__":

    raise SystemExit(test_safety_cap())
