
import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY", "").strip()

if not api_key:
    raise RuntimeError("Gemini API key not found in .env")

client = genai.Client(
    api_key=api_key,
    http_options=types.HttpOptions(
        timeout=15000,
        retry_options=types.HttpRetryOptions(attempts=1),
    ),
)

function = types.FunctionDeclaration(
    name="lookup_order_status",
    description="Look up the shipping status of an order using its order ID.",
    parameters_json_schema={
        "type": "object",
        "properties": {
            "order_id": {
                "type": "string",
                "description": "The order ID, for example A123.",
            }
        },
        "required": ["order_id"],
    },
)

tool = types.Tool(function_declarations=[function])

config = types.GenerateContentConfig(
    tools=[tool],
    tool_config=types.ToolConfig(
        function_calling_config=types.FunctionCallingConfig(
            mode="ANY",
            allowed_function_names=["lookup_order_status"],
        )
    ),
    automatic_function_calling=types.AutomaticFunctionCallingConfig(
        disable=True
    ),
    max_output_tokens=150,
)

try:
    print("Testing structured function calling...", flush=True)

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents="Find the status of order A123. Use the lookup_order_status function.",
        config=config,
    )

    print("\nRAW FUNCTION-CALL RESPONSE:")

    if response.function_calls:
        for call in response.function_calls:
            print("Function name:", call.name)
            print("Function arguments:", call.args)

        print("\nSUCCESS: Structured function call received!")

    else:
        print("No structured function call was returned.")
        print(response.text or "No text response.")

except Exception as error:
    print("\nERROR:", type(error).__name__)
    print("Details:", error)

finally:
    client.close()
