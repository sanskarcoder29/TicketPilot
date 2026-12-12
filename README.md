# TicketPilot – AI-Powered Support Ticket Triage Agent

TicketPilot is an AI-powered customer support ticket triage prototype built with Python and Google's Gemini API. It uses application-defined tools to classify support requests, retrieve order context, check simulated refund-review eligibility, and record cases that require human review.

Rather than relying only on generated text, TicketPilot follows a controlled tool-calling workflow: Gemini requests a tool, the Python application validates and executes the request, and the result is returned to the model before it continues or drafts a customer response.

## Overview

Customer-support requests often require more than a general language-model response. They may involve order information, issue classification, refund rules, or situations that should be reviewed by a person.

TicketPilot demonstrates a multi-tool agent architecture for these tasks. The agent reads structured support tickets, decides which available tools are relevant, gathers context through Python functions, and produces a suggested category and customer-facing draft reply.

The repository includes a 12-ticket fictional dataset, structured JSON results, local regression tests, and a simulated human-escalation workflow. It is a demonstration project: it is not connected to a live e-commerce platform, payment processor, shipping provider, or human support queue.

## Key Features

- Gemini API integration through the Google Gen AI Python SDK.
- Multi-round function calling that can execute multiple application-defined tools for one ticket.
- Four registered Python tools for classification, order lookup, refund-review eligibility, and human-review escalation.
- Batch processing of fictional support tickets from `tickets.json`.
- Structured ticket results saved to `triage_results.json`.
- A five-round tool-calling safety cap with warning and controlled finalization behaviour.
- Tool-request logging, including requested function names, arguments, and results.
- Application-level tool policies for sensitive or unsuitable tool selections.
- Duplicate-payment handling that avoids using merchandise refund rules to infer payment-transaction status.
- Simulated human-escalation records with reason validation and duplicate-escalation prevention.
- Request pacing and bounded retries for transient Gemini API errors.
- Local validation and regression tests that can run without making Gemini API requests.
- Environment-based API-key configuration.

## Available Tools

The agent exposes the following four Python tools to Gemini. The application, not the model, executes the functions.

### 1. `classify_ticket_category(text: str) -> str`

Classifies a support ticket into one of four categories:

- `billing`
- `shipping`
- `bug`
- `other`

The current classifier uses keyword-based scoring. Gemini decides when to request the tool; the Python function performs the classification.

### 2. `lookup_order_status(order_id: str) -> dict`

Retrieves an order record from the in-memory demonstration order database defined in `main.py`. A found record can include the order ID, product, shipping status, estimated delivery date, and tracking number. Unknown order IDs return a structured not-found result.

### 3. `check_refund_eligibility(order_id: str) -> dict`

Checks simulated merchandise refund-review eligibility using the order's status. The demonstration rules consider orders marked `Delivered` or `Cancelled` eligible for review. This tool does not approve, issue, or process an actual refund.

This tool is intended for explicit product refund or return requests. The application prevents it from being executed for detected duplicate-payment complaints because merchandise refund eligibility cannot verify payment transactions.

### 4. `escalate_to_human(reason: str) -> dict`

Creates a simulated human-review record when a ticket cannot be safely resolved with the available tools, when critical information conflicts, or when specialist review is required.

A successful escalation is stored in the ticket's `human_escalations` result field with the ticket ID, reason, status, and a `simulated` flag. Only one escalation record is allowed per ticket.

This is a local simulation only. It does not send an email, create an external support case, contact a support employee, or notify a real person.

## Agent Workflow

TicketPilot uses a manual multi-round Gemini function-calling loop.

```text
Support Ticket
      |
      v
Ticket Prompt + System Instructions
      |
      v
Gemini Model Request
      |
      v
Model Selects One or More Tools
      |
      v
Application Validates Tool Requests
      |
      v
Python Tool Dispatcher
      |
      +---- classify_ticket_category
      +---- lookup_order_status
      +---- check_refund_eligibility
      +---- escalate_to_human
      |
      v
Structured Tool Results
      |
      v
Results Returned to Gemini
      |
      +---- More tool calls? ---- Yes ----> Next agent round
      |
      No
      |
      v
Final Customer Reply + Suggested Category
      |
      v
Structured Ticket Result
      |
      v
triage_results.json
```

### Multi-Round Execution

1. The application loads and validates a ticket from `tickets.json`.
2. The agent prompt provides the ticket details, the agent's responsibilities, and the available tool descriptions.
3. Gemini requests one or more tools based on the ticket and the information it needs.
4. The application checks each request against its registered tools and application-level policies.
5. Approved tools execute locally, and their structured results are added to the conversation.
6. The tool results are sent back to Gemini. The model may request additional tools in another round.
7. The loop continues until Gemini returns a final non-tool-call response or the safety limit is reached.
8. The application records the suggested category, executed tools, blocked tool requests, escalation records, round information, and draft reply.
9. Results are saved to `triage_results.json`.

Function execution is restricted to the predefined Python tool registry. Gemini does not execute arbitrary Python code.

## Safety and Reliability Controls

### Five-Round Tool-Calling Limit

The agent allows a maximum of five tool-calling rounds per ticket. If the limit is reached, it stops further tool execution, logs a warning, and requests a final response without additional tools.

### Application-Level Tool Policies

Tool descriptions and prompts guide Gemini, while the application also applies deterministic checks before execution. For example, a duplicate-payment complaint must not use `check_refund_eligibility`, because the available order data cannot verify whether a payment transaction was duplicated.

### Human-Escalation Safeguards

Escalation reasons must be non-empty strings and are limited to 500 characters. The agent prevents more than one successful human-review record from being created for the same ticket during its processing.

### API Request Handling

The agent applies request pacing and bounded retries for configured transient API errors, including rate-limit and temporary service-availability responses. These controls reduce repeated requests but do not guarantee API availability or remove provider quota limits.

## Demonstration Data

### Support Tickets

`tickets.json` contains 12 fictional customer-support tickets. Each ticket includes the fields required by the agent:

- `ticket_id`
- `subject`
- `body`
- `customer_email`
- `order_id` (a string or `null`, depending on the ticket)

The tickets cover billing, shipping, software issues, refund requests, duplicate-payment concerns, and other support scenarios. The customer details are sample data for development and testing, not real customer records.

### Demonstration Orders

The in-memory order database in `main.py` contains six fictional order records:

- `A123` – Wireless Headphones – Shipped
- `B456` – Mechanical Keyboard – Delivered
- `C789` – Wireless Mouse – Processing
- `D234` – Laptop Stand – Out for Delivery
- `E567` – USB-C Hub – Delayed
- `F890` – Bluetooth Speaker – Cancelled

The records are used only for demonstration. TicketPilot does not retrieve live order or shipment information.

## Project Structure

```text
TicketPilot/
|
|-- agent.py                 # Multi-round Gemini ticket triage agent
|-- tools.py                 # Tool implementations and tool dispatcher
|-- escalation.py            # Simulated human-escalation function
|-- main.py                  # Demonstration order database and order lookup
|-- tickets.json             # Fictional support-ticket dataset
|-- triage_results.json      # Saved ticket-processing results
|-- safety_cap_test.py       # Five-round safety-cap regression tests
|-- escalation_test.py       # Human-escalation tests
|-- tool_call_test.py        # Standalone Gemini function-calling test
|-- requirements.txt         # Python dependencies
|-- .env.example             # Environment-variable template
|-- .gitignore               # Files excluded from version control
|-- README.md                # Project documentation
|
|-- .env                     # Local API credentials (not committed)
|-- .venv/                   # Local Python virtual environment (not committed)
```

The `.env` file and `.venv` directory are local development files and are excluded from version control.

## Technology Stack

- **Python 3.11 or newer** – Application logic and tool execution.
- **Google Gemini API** – Ticket reasoning, tool selection, and customer-response drafting.
- **Google Gen AI Python SDK** – Gemini API integration (`google-genai`).
- **Function Calling** – Structured communication between Gemini and application-defined Python tools.
- **JSON** – Ticket input, function arguments, tool results, and saved triage output.
- **python-dotenv** – Loading the Gemini API key from a local `.env` file.
- **Git and GitHub** – Version control and source-code hosting.

### Configured Model

`gemini-3.5-flash-lite`

The model name is configured in `agent.py`.

## Installation and Setup

### Prerequisites

- Python 3.11 or newer
- pip
- Git
- A Google AI Studio API key
- Internet access for Gemini API requests

### 1. Clone the Repository

```bash
git clone https://github.com/sanskarcoder29/TicketPilot.git
cd TicketPilot
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

For Windows Command Prompt:

```bat
call .venv\Scripts\activate.bat
```

For macOS or Linux:

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

The repository pins these dependencies in `requirements.txt`:

- `google-genai==3.8.0`
- `python-dotenv==1.2.4`

### 5. Configure the Gemini API Key

Create a local `.env` file from the template.

For Windows Command Prompt:

```bat
copy .env.example .env
```

For macOS or Linux:

```bash
cp .env.example .env
```

Open `.env` and set your key:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Create an API key through [Google AI Studio](https://aistudio.google.com/apikey). Never commit or publicly share the actual key.

## Running TicketPilot

Run commands from the repository root with the virtual environment activated.

### Validate the Ticket Dataset

```bash
python agent.py --validate-only
```

This validates the local ticket dataset and does not make a Gemini API request.

### Process All Tickets

```bash
python agent.py
```

The agent processes the tickets in `tickets.json`, logs tool calls and results, prints ticket summaries, and saves the results to `triage_results.json`. This command makes Gemini API requests and is subject to the configured model's availability and quota limits.

### Process One Ticket

```bash
python agent.py --ticket-id TKT-1003
```

Replace `TKT-1003` with the ID of a ticket in `tickets.json`. This command makes Gemini API requests for the selected ticket.

### Retry Previously Failed Tickets

```bash
python agent.py --retry-failed
```

This recovery mode targets tickets recorded as failed and preserves previously successful ticket results. It makes Gemini API requests for the tickets being retried.

### Run the Original Order-Lookup Self-Tests

```bash
python main.py --self-test
```

This runs local tests for the demonstration order lookup function and does not call Gemini.

## Testing

The following checks can be run locally from the repository root.

### Python Syntax Check

```bash
python -m py_compile agent.py tools.py escalation.py escalation_test.py safety_cap_test.py main.py
```

### Human-Escalation Tests

```bash
python escalation_test.py
```

These tests cover tool registration, escalation-reason validation, and recording one escalation while preventing duplicate records. They do not require a Gemini API request.

### Safety-Cap Regression Tests

```bash
python safety_cap_test.py
```

The regression test verifies that the agent stops after five tool-calling rounds, does not execute a sixth tool call, logs a warning, and generates a controlled final response. The test uses a local test setup rather than a live Gemini request.

### JSON File Validation

```bash
python -m json.tool tickets.json > nul
python -m json.tool triage_results.json > nul
```

The commands above use Windows Command Prompt redirection. To validate either file on macOS or Linux, run `python -m json.tool tickets.json` or `python -m json.tool triage_results.json` without redirection.

### Standalone Gemini Function-Calling Test

```bash
python tool_call_test.py
```

This is an API-based test. It sends a request to Gemini and may consume API quota.

## Understanding `triage_results.json`

The agent saves one result object per processed ticket. Results can include:

- `ticket_id` – The processed ticket identifier.
- `category` – The suggested category: billing, shipping, bug, or other.
- `tools_called` – Names of tools that were successfully executed.
- `tool_calls_blocked` – Tool requests that were not executed because of an application-level policy or restriction.
- `human_escalations` – Simulated human-review records, including the reason and status.
- `tool_rounds` – Number of tool-calling rounds used for the ticket.
- `safety_cap_reached` – Whether the five-round limit was reached.
- `category_fallback_used` – Whether the application used a category fallback.
- `draft_reply` – The generated customer-facing response draft.

The JSON file is updated as processing progresses. Its contents reflect the most recent execution; the escalation count can vary depending on the tickets and the model's tool-selection decisions.

## Security and Scope Notes

- Store the Gemini API key in `.env`; do not hard-code it in Python files.
- Keep `.env` and `.venv/` out of version control.
- The application executes only registered Python tools; it does not allow Gemini to run arbitrary code.
- Order, ticket, and customer details in this repository are fictional demonstration data.
- Refund eligibility is a simulated review rule, not an actual refund decision or transaction.
- Human escalation is a simulated record only. It does not notify or contact a real person.
- The application cannot inspect bank or payment-processor transactions and cannot verify whether a duplicate charge occurred.
- The project is not connected to a production e-commerce, shipping, payment, or customer-support system.

## Future Enhancements

Potential future directions include:

- Retrieval-Augmented Generation for policy-grounded support responses.
- Persistent storage for tickets, orders, and review records.
- Integration with a real support platform and authenticated human-review workflow.
- A service API and user interface for ticket submission and review.
- More comprehensive evaluation of classification, tool selection, and response quality.
- Expanded policy controls, observability, and audit logging.

## Project Objective

TicketPilot explores how Large Language Models can be combined with structured function calling, application-controlled tools, safety controls, and human review to build more reliable customer-support workflows.

The project focuses on making agent behaviour observable and controlled: the model can request actions, while the Python application validates those requests, executes approved tools, records the outcomes, and preserves clear boundaries when human review is needed.

---

**TicketPilot – Making Customer Support Smarter with AI.**
