
"""
TicketPilot - Support Ticket Triage Agent
Week 1: Your First Tool-Calling LLM Call

Organization: SkillMe
Role: AI Engineer Intern
Model: Gemini 3.5 Flash-Lite

Features:
- Manual Gemini function calling
- Local simulated order database
- Order status lookup
- Raw API response inspection
- Honest unknown-order handling
- API key protection
- Local self-tests
- Bounded network requests
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google import genai
from google.genai import types


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent
ENV_FILE = PROJECT_DIR / ".env"

load_dotenv(dotenv_path=ENV_FILE)

API_KEY = os.getenv("GEMINI_API_KEY", "").strip()

MODEL_NAME = "gemini-3.5-flash-lite"

TOOL_NAME = "lookup_order_status"

MAX_OUTPUT_TOKENS = 512

REQUEST_TIMEOUT_MS = 20000


# ============================================================
# 2. SYSTEM INSTRUCTIONS
# ============================================================

SYSTEM_INSTRUCTION = """
You are TicketPilot, a reliable customer support assistant.

Your responsibility is to help customers check their
order status using the available Python lookup tool.

IMPORTANT RULES:

1. You must use lookup_order_status for order status,
   delivery, and tracking questions.

2. Extract the order ID from the customer's message.

3. Never invent order information.

4. Never assume an order exists without checking
   the Python function result.

5. Treat the Python function result as the
   single source of truth.

6. If an order is not found, clearly tell the
   customer that the order ID could not be found.

7. Never invent delivery dates or tracking numbers.

8. Respond in clear, friendly, professional language.

9. Do not expose internal implementation details
   to the customer.
"""


# ============================================================
# 3. SIMULATED ORDER DATABASE
# ============================================================
#
# NOTE:
# These are fictional demonstration records.
# They are not connected to a real shipping company.
#

ORDERS: dict[str, dict[str, Any]] = {

    "A123": {
        "order_id": "A123",
        "item": "Wireless Headphones",
        "status": "Shipped",
        "estimated_delivery": "2026-12-10",
        "tracking_number": "TRK1001",
    },

    "B456": {
        "order_id": "B456",
        "item": "Mechanical Keyboard",
        "status": "Delivered",
        "estimated_delivery": "2026-12-06",
        "tracking_number": "TRK1002",
    },

    "C789": {
        "order_id": "C789",
        "item": "Wireless Mouse",
        "status": "Processing",
        "estimated_delivery": "2026-12-12",
        "tracking_number": "TRK1003",
    },

    "D234": {
        "order_id": "D234",
        "item": "Laptop Stand",
        "status": "Out for Delivery",
        "estimated_delivery": "2026-12-08",
        "tracking_number": "TRK1004",
    },

    "E567": {
        "order_id": "E567",
        "item": "USB-C Hub",
        "status": "Delayed",
        "estimated_delivery": "2026-12-11",
        "tracking_number": "TRK1005",
    },

    "F890": {
        "order_id": "F890",
        "item": "Bluetooth Speaker",
        "status": "Cancelled",
        "estimated_delivery": None,
        "tracking_number": None,
    },

}


# ============================================================
# 4. PYTHON TOOL FUNCTION
# ============================================================

def lookup_order_status(order_id: str) -> dict[str, Any]:
    """
    Look up the shipping status of an order.

    Args:
        order_id: Unique customer order identifier.

    Returns:
        A dictionary containing order information
        or an honest not-found response.
    """

    if not isinstance(order_id, str) or not order_id.strip():

        return {
            "found": False,
            "message": "A valid order ID is required.",
        }

    normalized_id = order_id.strip().upper()

    order = ORDERS.get(normalized_id)

    if order is None:

        return {
            "found": False,
            "order_id": normalized_id,
            "message": "Order ID not found in the demo database.",
        }

    return {
        "found": True,
        "order": order.copy(),
    }


# ============================================================
# 5. LOCAL SELF-TESTS
# ============================================================

def run_local_self_tests() -> int:
    """
    Test the Python lookup function without calling Gemini.

    These tests do not consume API quota.
    """

    print("\nTICKETPILOT - LOCAL SELF-TESTS")
    print("=" * 55)

    tests = [

        (
            "Known order A123",
            lookup_order_status("A123")["found"] is True,
        ),

        (
            "Known order B456",
            lookup_order_status("B456")["found"] is True,
        ),

        (
            "Case-insensitive lookup",
            lookup_order_status("a123")["found"] is True,
        ),

        (
            "Unknown order Z999",
            lookup_order_status("Z999")["found"] is False,
        ),

        (
            "Empty order ID",
            lookup_order_status("")["found"] is False,
        ),

        (
            "Whitespace handling",
            lookup_order_status(" A123 ")["found"] is True,
        ),

    ]

    passed = 0

    for description, result in tests:

        if result:

            print(f"[PASS] {description}")
            passed += 1

        else:

            print(f"[FAIL] {description}")

    print("=" * 55)

    print(f"Results: {passed}/{len(tests)} tests passed")

    if passed == len(tests):

        print("SUCCESS: All local tests passed!")

        return 0

    print("ERROR: Some local tests failed.")

    return 1


# ============================================================
# 6. GEMINI TOOL DECLARATION
# ============================================================

order_status_function = types.FunctionDeclaration(

    name=TOOL_NAME,

    description=(
        "Retrieve the current order status, estimated "
        "delivery date, and tracking number using a "
        "customer's unique order ID. Call this function "
        "when a customer asks about order status, "
        "shipping, delivery, or tracking."
    ),

    parameters_json_schema={

        "type": "object",

        "properties": {

            "order_id": {

                "type": "string",

                "description": (
                    "The unique order identifier, "
                    "for example A123."
                ),

            }

        },

        "required": ["order_id"],

    },

)


ORDER_TOOL = types.Tool(

    function_declarations=[
        order_status_function
    ]

)


# ============================================================
# 7. GEMINI CLIENT
# ============================================================

def create_gemini_client() -> genai.Client:
    """
    Create a Gemini client with bounded request timeouts.

    Automatic retries are limited to avoid long waits
    during temporary API availability problems.
    """

    if not API_KEY:

        raise RuntimeError(
            "Gemini API key not found. "
            "Check the GEMINI_API_KEY entry in .env."
        )

    return genai.Client(

        api_key=API_KEY,

        http_options=types.HttpOptions(

            timeout=REQUEST_TIMEOUT_MS,

            retry_options=types.HttpRetryOptions(
                attempts=1
            ),

        ),

    )


# ============================================================
# 8. RAW RESPONSE DISPLAY
# ============================================================

def print_raw_response(response: Any) -> None:
    """
    Display the raw structured Gemini response.

    This helps inspect the tool-call process for
    internship evaluation and debugging.
    """

    print("\n" + "=" * 65)

    print("RAW GEMINI API RESPONSE")

    print("=" * 65)

    print(

        response.model_dump_json(
            indent=2,
            exclude_none=True,
        )

    )

    print("=" * 65)


# ============================================================
# 9. MANUAL TOOL EXECUTION
# ============================================================

def execute_tool(
    function_name: str,
    arguments: dict[str, Any],
) -> dict[str, Any]:
    """
    Execute only the explicitly registered Python tool.

    The model never executes arbitrary Python code.
    """

    if function_name != TOOL_NAME:

        return {
            "error": "Unsupported function requested.",
        }

    order_id = arguments.get("order_id", "")

    return lookup_order_status(order_id)


# ============================================================
# 10. MAIN AGENT WORKFLOW
# ============================================================

def run_ticketpilot(user_question: str) -> int:
    """
    Execute the complete manual tool-calling workflow.

    Flow:
        Customer question
              |
              v
        Gemini API
              |
              v
        Function call
              |
              v
        Local Python execution
              |
              v
        Function response
              |
              v
        Gemini final answer
    """

    client: genai.Client | None = None

    try:

        # ----------------------------------------------------
        # STEP 1: INITIALIZE GEMINI
        # ----------------------------------------------------

        print("\nInitializing TicketPilot...")

        client = create_gemini_client()

        print("Model:", MODEL_NAME)

        print("Manual function calling: Enabled")

        # ----------------------------------------------------
        # STEP 2: PREPARE CUSTOMER MESSAGE
        # ----------------------------------------------------

        user_content = types.Content(

            role="user",

            parts=[

                types.Part.from_text(
                    text=user_question
                )

            ],

        )

        # ----------------------------------------------------
        # STEP 3: SEND TOOL-CALLING REQUEST
        # ----------------------------------------------------

        print("\nSending customer question to Gemini...")

        request_config = types.GenerateContentConfig(

            system_instruction=SYSTEM_INSTRUCTION,

            tools=[ORDER_TOOL],

            tool_config=types.ToolConfig(

                function_calling_config=(
                    types.FunctionCallingConfig(

                        # This application is specifically
                        # an order-status lookup prototype.
                        # ANY requires the model to request
                        # an available function.

                        mode="ANY",

                        allowed_function_names=[
                            TOOL_NAME
                        ],

                    )
                ),

            ),

            # We execute the function ourselves.
            automatic_function_calling=(
                types.AutomaticFunctionCallingConfig(
                    disable=True
                )
            ),

            max_output_tokens=MAX_OUTPUT_TOKENS,

        )

        response = client.models.generate_content(

            model=MODEL_NAME,

            contents=user_content,

            config=request_config,

        )

        # ----------------------------------------------------
        # STEP 4: INSPECT RAW MODEL RESPONSE
        # ----------------------------------------------------

        print_raw_response(response)

        # ----------------------------------------------------
        # STEP 5: EXTRACT FUNCTION CALL
        # ----------------------------------------------------

        function_calls = response.function_calls or []

        if not function_calls:

            print("\nERROR: No function call was returned.")

            print(
                "Model response:",
                response.text or "No response text.",
            )

            return 1

        if len(function_calls) > 5:

            print(
                "\nERROR: Unexpected number of "
                "function calls. Request stopped."
            )

            return 1

        if not response.candidates:

            print("\nERROR: Gemini returned no candidates.")

            return 1

        model_content = response.candidates[0].content

        if model_content is None:

            print("\nERROR: Model function-call content is missing.")

            return 1

        print("\n" + "=" * 65)

        print("FUNCTION CALL DETECTED")

        print("=" * 65)

        function_response_parts = []

        # ----------------------------------------------------
        # STEP 6: EXECUTE PYTHON FUNCTION LOCALLY
        # ----------------------------------------------------

        for function_call in function_calls:

            function_name = function_call.name

            arguments = function_call.args or {}

            if not isinstance(arguments, dict):

                arguments = {}

            print("\nRequested function:", function_name)

            print(
                "Function arguments:",
                json.dumps(arguments, ensure_ascii=False),
            )

            tool_result = execute_tool(

                function_name,

                arguments,

            )

            print("\nLOCAL PYTHON TOOL RESULT:")

            print(

                json.dumps(
                    tool_result,
                    indent=4,
                    ensure_ascii=False,
                )

            )

            # ------------------------------------------------
            # STEP 7: PREPARE FUNCTION RESPONSE PART
            # ------------------------------------------------

            response_arguments = {

                "name": function_name,

                "response": {
                    "result": tool_result
                },

            }

            # Preserve the function-call ID when available.
            if function_call.id:

                response_arguments["id"] = function_call.id

            function_response_part = (
                types.Part.from_function_response(
                    **response_arguments
                )
            )

            function_response_parts.append(
                function_response_part
            )

        # ----------------------------------------------------
        # STEP 8: RETURN TOOL RESULT TO GEMINI
        # ----------------------------------------------------

        print(
            "\nSending Python function result back to Gemini..."
        )

        function_response_content = types.Content(

            # Gemini's generate_content conversation
            # accepts user and model roles.
            # The SDK chat implementation also uses
            # role="user" for manual function responses.

            role="user",

            parts=function_response_parts,

        )

        final_config = types.GenerateContentConfig(

            system_instruction=SYSTEM_INSTRUCTION,

            tools=[ORDER_TOOL],

            tool_config=types.ToolConfig(

                function_calling_config=(
                    types.FunctionCallingConfig(
                        mode="NONE"
                    )
                ),

            ),

            max_output_tokens=MAX_OUTPUT_TOKENS,

        )

        # ----------------------------------------------------
        # STEP 9: REQUEST FINAL NATURAL-LANGUAGE ANSWER
        # ----------------------------------------------------

        final_response = client.models.generate_content(

            model=MODEL_NAME,

            contents=[

                user_content,

                model_content,

                function_response_content,

            ],

            config=final_config,

        )

        # ----------------------------------------------------
        # STEP 10: DISPLAY FINAL ANSWER
        # ----------------------------------------------------

        print("\n" + "=" * 65)

        print("TICKETPILOT - FINAL CUSTOMER RESPONSE")

        print("=" * 65)

        if final_response.text:

            print(final_response.text)

        else:

            print(
                "The model did not return a final text response."
            )

            return 1

        print("\n" + "=" * 65)

        print("TOOL-CALLING WORKFLOW COMPLETED SUCCESSFULLY")

        print("=" * 65)

        return 0

    except Exception as error:

        print("\n" + "=" * 65)

        print("TICKETPILOT ERROR")

        print("=" * 65)

        print("Error type:", type(error).__name__)

        print("Details:", str(error))

        print(
            "\nCheck your internet connection, API access, "
            "model availability, and project configuration."
        )

        return 1

    finally:

        if client is not None:

            client.close()


# ============================================================
# 11. APPLICATION ENTRY POINT
# ============================================================

def main() -> int:
    """
    Start TicketPilot.

    Usage:
        python main.py
        python main.py --self-test
    """

    parser = argparse.ArgumentParser(

        description=(
            "TicketPilot - Support Ticket Triage Agent"
        )

    )

    parser.add_argument(

        "--self-test",

        action="store_true",

        help=(
            "Run local order lookup tests "
            "without calling Gemini."
        ),

    )

    args = parser.parse_args()

    # Run local tests if requested.
    if args.self_test:

        return run_local_self_tests()

    print("\n" + "=" * 65)

    print("TICKETPILOT")

    print("SUPPORT TICKET TRIAGE AGENT")

    print("=" * 65)

    print("\nModel:", MODEL_NAME)

    print("\nAvailable demonstration order IDs:")

    for order_id in ORDERS:

        print("  -", order_id)

    print(
        "\nThis prototype handles order status, "
        "shipping, and tracking questions."
    )

    user_question = input(
        "\nCustomer: "
    ).strip()

    if not user_question:

        print("\nERROR: Please enter a customer question.")

        return 1

    return run_ticketpilot(user_question)


if __name__ == "__main__":

    sys.exit(main())
