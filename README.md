# TicketPilot – AI-Powered Support Ticket Triage Agent

TicketPilot is an AI-powered support ticket triage system that demonstrates how a Large Language Model (LLM), structured function calling, Retrieval-Augmented Generation (RAG), and application-level safeguards can work together to support customer-service workflows.

Developed over **four weeks as part of the SkillMe AI Engineer Internship**, TicketPilot progressed from a first Gemini tool-calling integration into a multi-tool support agent, a policy-grounded retrieval workflow, and a FastAPI service with automated evaluation and batch processing.

The application uses Google's Gemini API to analyze incoming support tickets, select from registered application tools, retrieve relevant policy information, draft evidence-grounded responses, and flag cases that require human review.

> **Project scope:** TicketPilot is an educational demonstration. The included customers, orders, tickets, and policies are fictional. It does not connect to a real order-management system or contact real support staff.

## Project Links

- **GitHub repository:** <https://github.com/sanskarcoder29/TicketPilot>
- **Clone URL:** `https://github.com/sanskarcoder29/TicketPilot.git`

## Project Overview

- **Project name:** TicketPilot
- **Project type:** AI-powered support ticket triage agent
- **Program:** SkillMe AI Engineer Internship
- **Development period:** Four weeks
- **Programming language:** Python
- **LLM:** Google Gemini
- **Embedding model:** `gemini-embedding-001`
- **Backend framework:** FastAPI
- **Request validation:** Pydantic
- **API documentation:** Swagger UI / OpenAPI
- **Retrieval approach:** Retrieval-Augmented Generation (RAG)

## Key Features

- AI-powered support-ticket classification.
- Gemini structured function calling.
- Multi-tool orchestration through a bounded agent loop.
- Sample order-status lookup.
- Preliminary refund-review eligibility checks.
- Simulated human-review escalation.
- Policy-document retrieval using semantic similarity.
- Evidence-grounded draft response generation.
- Source filename and chunk-level citation metadata.
- Policy citation validation.
- Heuristic confidence scoring and escalation safeguards.
- Registered-tool restrictions and blocked-tool-request tracking.
- A configurable maximum of five tool-calling rounds.
- FastAPI endpoints for health checks and ticket triage.
- Batch processing of up to ten tickets per request.
- Pydantic request validation and structured error responses.
- API-level rate limiting.
- Structured request logging.
- Automated evaluation against a ground-truth ticket dataset.
- RAG regression tests and embedding-cache reuse.
- Top-K retrieval sensitivity experiment.

## Four-Week Development Journey

### Week 1 – First Tool-Calling LLM Integration

The first week focused on understanding how an LLM can decide when an application function is needed and how the application can execute that function safely.

Key work:

- Set up the initial TicketPilot project structure.
- Configured Google Gemini API access through an environment variable.
- Implemented the initial `lookup_order_status` function.
- Defined the function declaration/schema for Gemini.
- Implemented the tool-calling request and response flow.
- Executed the requested Python function in the application.
- Returned the function result to Gemini to generate a final response.
- Added handling for unknown order IDs and sample order data.
- Added a local structured function-call test.

**Outcome:** A working foundation for an LLM application that can request and use an application-defined function instead of relying only on free-form text generation.

### Week 2 – Multi-Tool Customer Support Triage Agent

The second week expanded the initial function-calling example into a multi-tool ticket-triage agent.

The core support workflow included these tools:

1. **`classify_ticket_category`** – Classifies incoming tickets into categories such as billing, shipping, bug, and other.
2. **`lookup_order_status`** – Retrieves order and shipment details from the local demonstration dataset.
3. **`check_refund_eligibility`** – Performs a preliminary refund-review eligibility check using the available sample order information and rules.

Additional work:

- Implemented a multi-round Gemini function-calling loop.
- Added structured tool inputs and outputs.
- Reused a controlled application tool registry.
- Added a maximum of five tool-calling rounds to bound agent execution.
- Added handling for unsupported or blocked tool requests.
- Used fictional support tickets to exercise the multi-tool workflow.

**Week 2 stretch goal – Simulated human escalation:**

- Implemented `escalate_to_human` to record requests that require human review.
- Added reason validation and a bounded reason length.
- Recorded escalation status and ticket context in the local result.
- Prevented duplicate escalation calls for the same ticket execution.
- Made the simulated nature of the escalation explicit: no real person is contacted or notified.

**Outcome:** TicketPilot evolved into a controlled multi-tool support agent with an explicit human-review path.

### Week 3 – Retrieval-Augmented Generation for Policy-Grounded Replies

The third week focused on grounding policy-related responses in a local document collection rather than asking the LLM to rely on unsupported assumptions.

Key work:

- Created five fictional policy documents covering billing, escalation, refunds, returns, and shipping.
- Implemented the `search_policy_docs` tool and connected it to the agent.
- Added policy-document loading and text chunking.
- Generated semantic embeddings using `gemini-embedding-001`.
- Implemented cosine-similarity retrieval.
- Added a minimum relevance threshold to filter weak matches.
- Implemented preferred-source ranking without bypassing the relevance threshold.
- Added content-hash-based embedding caching so unchanged chunks can reuse vectors.
- Added source filename, chunk ID, and similarity metadata to retrieved evidence.
- Implemented citation extraction and validation.
- Added honest fallback behavior when the available policy documents do not support an answer.
- Added RAG integration and unknown-policy regression tests.

**Week 3 stretch goal – Top-K retrieval sensitivity experiment:**

- Implemented a comparison of retrieval settings using `top_k=1` and `top_k=3`.
- Evaluated three selected tricky ticket scenarios.
- Saved the paired retrieval results and heuristic quality-check results in `top_k_sensitivity_results.json`.

**Outcome:** TicketPilot gained a policy-retrieval workflow that can attach source evidence to draft responses and decline to confirm policy details when the knowledge base does not provide sufficient support.

### Week 4 – FastAPI, Evaluation, Guardrails, and Batch Processing

The fourth week focused on making the existing agent accessible through an API and measuring its behavior against a defined evaluation dataset.

#### 1. FastAPI REST API

Implemented the following endpoints:

- **`GET /health`** – Returns the application health status and version.
- **`POST /triage`** – Processes one support ticket through the existing agent pipeline.
- **`POST /triage/batch`** – Processes a batch of up to ten tickets through the same agent pipeline.

#### 2. Input Validation and Safe Failure Handling

- Added Pydantic request models.
- Rejects missing or empty required ticket fields, including subject and body.
- Added structured handling for request-validation errors.
- Wrapped agent processing so unexpected processing failures can be returned as controlled API errors rather than being exposed as unhandled application exceptions.
- Kept the API thin: it calls the same agent implementation used by the evaluation workflow.

#### 3. Confidence and Escalation Guardrails

- Added a confidence score and a description of the scoring method to triage results.
- Added safeguards for low-confidence or insufficiently grounded cases.
- Added escalation outcomes for cases that should not be answered with an unsupported guess.
- Preserved escalation records and the transparency note explaining that escalation is simulated.

The current confidence score uses a weighted primary-intent keyword heuristic. **It is not a calibrated probability.**

#### 4. Request Logging and Rate Limiting

- Added structured request logging to `logs/triage_api.log`.
- Logs include operational fields such as ticket ID, category, tools called, confidence score, outcome, and timestamp.
- Added API-level request rate limiting and verified that excess requests receive an HTTP 429 response.
- A batch request counts as one HTTP request for the API-level limiter; its tickets are processed sequentially.

#### 5. Automated Evaluation Framework

- Created `eval_tickets.json` with twelve fictional ground-truth tickets.
- Implemented `evaluate.py` to run tickets through the API/agent workflow and compare results with expected behavior.
- Evaluates category accuracy, tool-call correctness, policy retrieval/citation correctness, and escalation accuracy.
- Prints a pass/fail summary and overall accuracy.
- Saves a machine-readable evaluation report.

**Recorded final evaluation on December 22, 2026:**

- Dataset size: 12 tickets.
- Passed: 12.
- Failed: 0.
- Category accuracy: 100%.
- Tool correctness: 100%.
- Policy correctness: 100% on the policy-evaluated cases.
- Escalation accuracy: 100%.
- Overall evaluation accuracy: 100%.

These are results on the included twelve-ticket demonstration dataset and configured evaluation checks. They are not a guarantee of performance on arbitrary real-world customer-support traffic.

#### 6. Week 4 Stretch Goal – Batch Ticket Processing API

Implemented and tested the optional batch endpoint, `POST /triage/batch`.

The endpoint supports:

- Up to ten tickets in one request.
- Sequential processing through the existing agent pipeline.
- Per-ticket success/failure status.
- Per-ticket processing latency.
- Total batch latency.
- Error details for an individual ticket that fails.
- Continuing through the batch when an individual ticket fails.

A local Swagger UI test processed two tickets successfully, with two successes and zero failures. The observed total latency for that test was approximately 21.3 seconds; actual latency depends on network and model-service response times.

**Outcome:** TicketPilot became an API-accessible, batch-capable, and automatically evaluated AI support-ticket triage system.

## System Architecture

TicketPilot uses a modular architecture that separates API handling, agent orchestration, application tools, policy retrieval, and evaluation.

### Main Components

1. **API layer (`api.py`)** – Accepts HTTP requests, validates input, invokes the agent, applies API-level controls, and returns structured responses.
2. **Agent orchestrator (`agent.py`)** – Coordinates Gemini interactions, registered tool execution, multi-step tool calling, and final response generation.
3. **Tool layer (`tools.py`, `escalation.py`)** – Implements ticket classification, order lookup, preliminary refund checks, policy search integration, and simulated escalation.
4. **RAG layer (`rag.py`)** – Loads and chunks policy documents, generates and reuses embeddings, ranks relevant evidence, and supplies citation metadata.
5. **Policy knowledge base (`policy_docs/`)** – Contains fictional demonstration policies for billing, escalation, refunds, returns, and shipping.
6. **Evaluation layer (`evaluate.py`)** – Compares actual triage outputs with expected categories, tool usage, policy evidence, and escalation requirements.

### Registered Application Tools

The integrated agent uses five application-defined tools:

- `classify_ticket_category`
- `lookup_order_status`
- `check_refund_eligibility`
- `escalate_to_human`
- `search_policy_docs`

The tools run application code registered by the project. The model does not receive permission to execute arbitrary Python code.

### Processing Workflow

1. A ticket is submitted to the API or passed to the agent directly.
2. The API validates the request when the API is used.
3. Gemini analyzes the ticket and may request a registered application tool.
4. The application validates and executes permitted tool requests.
5. The RAG component retrieves relevant policy evidence when needed.
6. Retrieved evidence is returned with source and chunk metadata and is checked by the citation-validation logic.
7. Confidence and escalation safeguards are applied.
8. The agent creates a structured triage result and draft reply.
9. The API returns the result and records operational log information.

## Retrieval-Augmented Generation (RAG)

TicketPilot uses a local document-based RAG pipeline for policy-related questions.

### Policy Documents

The demonstration knowledge base contains:

- `billing_policy.txt`
- `escalation_policy.txt`
- `refund_policy.txt`
- `returns_policy.txt`
- `shipping_policy.txt`

### Retrieval Pipeline

1. Policy documents are loaded from `policy_docs/`.
2. Documents are divided into text chunks.
3. Each chunk receives a source filename and stable chunk identifier.
4. Gemini generates semantic embeddings for new or changed chunks.
5. Embeddings are stored in `policy_embeddings.json`.
6. The incoming policy query is converted into an embedding.
7. Cosine similarity ranks candidate chunks.
8. A relevance threshold filters weak matches.
9. Preferred-source ranking can prioritize a relevant policy source without bypassing the relevance threshold.
10. Retrieved evidence is returned with source, chunk ID, and similarity metadata.

### Embedding Cache

TicketPilot uses content hashes to identify unchanged policy chunks. Existing vectors can be reused when the underlying chunk text has not changed, reducing unnecessary embedding requests.

### Citation Validation and Missing Evidence

Citation metadata includes the source filename, chunk ID, and similarity score. The application validates citation information before treating retrieved content as policy evidence. If the available documents do not sufficiently support an answer, the agent should state that the policy cannot be confirmed rather than inventing a rule.

## API Reference

The API runs locally by default.

- **Base URL:** `http://127.0.0.1:8000`
- **Swagger UI:** `http://127.0.0.1:8000/docs`
- **OpenAPI specification:** `http://127.0.0.1:8000/openapi.json`

### `POST /triage`

Processes one ticket.

Example request:

```json
{
  "ticket_id": "DEMO-001",
  "subject": "Delayed shipment",
  "body": "My shipment is delayed. Please check the delivery status.",
  "customer_email": "demo@example.test",
  "order_id": "E567"
}
```

The response can include:

- Ticket ID and predicted category.
- Draft customer reply.
- Tools used and blocked tool requests.
- Human-escalation records.
- Policy retrieval status and citations.
- Citation-validation status.
- Safety-cap and category-fallback status.
- Confidence score and scoring method.
- Final triage outcome.

### `POST /triage/batch`

Processes up to ten tickets in one request.

Example request:

```json
{
  "tickets": [
    {
      "ticket_id": "BATCH-001",
      "subject": "Delayed shipment",
      "body": "My shipment is delayed. Please check the delivery status.",
      "customer_email": "demo@example.test",
      "order_id": "E567"
    },
    {
      "ticket_id": "BATCH-002",
      "subject": "Application crash",
      "body": "My application crashes whenever I open order history.",
      "customer_email": "demo@example.test",
      "order_id": null
    }
  ]
}
```

The batch response includes the total ticket count, success and failure counts, total latency, individual ticket results, per-ticket latency, and error details where applicable.

### `GET /health`

Returns the API health status, application name, and version.

## Technology Stack

- **Language:** Python
- **LLM and function calling:** Google Gemini API, Google GenAI SDK
- **Backend:** FastAPI, Uvicorn
- **Validation:** Pydantic
- **Retrieval:** RAG, Gemini embeddings, cosine similarity
- **Embedding model:** `gemini-embedding-001`
- **API documentation:** Swagger UI, OpenAPI
- **Configuration:** python-dotenv, environment variables
- **Testing:** Python regression tests and a ground-truth evaluation dataset
- **Version control:** Git and GitHub

## Project Structure

The main project files are organized as follows. Runtime-generated files may appear after running the application or tests.

```text
TicketPilot/
│
├── agent.py
├── api.py
├── main.py
├── tools.py
├── escalation.py
├── rag.py
├── create_policy_docs.py
│
├── policy_docs/
│   ├── billing_policy.txt
│   ├── escalation_policy.txt
│   ├── refund_policy.txt
│   ├── returns_policy.txt
│   └── shipping_policy.txt
│
├── policy_embeddings.json
├── tickets.json
├── triage_results.json
│
├── eval_tickets.json
├── evaluate.py
├── evaluation_report_week4_final_20261222.json
│
├── tool_call_test.py
├── safety_cap_test.py
├── escalation_test.py
├── week3_rag_integration_test.py
├── unknown_policy_end_to_end_test.py
├── top_k_sensitivity_test.py
├── top_k_sensitivity_results.json
│
├── requirements.txt
├── .env.example
├── .gitignore
├── README.md
│
└── logs/  # Generated locally; excluded from version control
    └── triage_api.log
```

`logs/` and its log file are generated locally when the API runs. Local virtual environments, secrets, backup folders, and intermediate evaluation reports should not be committed.

## Installation and Setup

### Prerequisites

- Python 3.10 or a compatible newer version supported by the installed dependencies.
- A Google Gemini API key.
- Git.
- Internet access for Gemini model and embedding requests.

### 1. Clone the Repository

```bash
git clone https://github.com/sanskarcoder29/TicketPilot.git
cd TicketPilot
```

### 2. Create and Activate a Virtual Environment

**Windows Command Prompt:**

```bat
python -m venv .venv
.venv\Scripts\activate
```

**macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the Gemini API Key

Create a `.env` file in the project root. You can use `.env.example` as a reference.

Add:

```env
GEMINI_API_KEY=your_gemini_api_key
```

Replace the placeholder with your own API key. Never commit the real `.env` file or paste API credentials into public logs or source code.

## Running the Project

### Step 1. Generate the Policy Documents

```bash
python create_policy_docs.py
```

This creates the fictional demonstration policy files used by the RAG pipeline.

### Step 2. Build or Update the Policy Embedding Index

```bash
python rag.py --index
```

This creates or updates `policy_embeddings.json`. New or modified policy chunks may trigger external Gemini embedding API requests. Unchanged chunks can reuse cached embeddings.

### Step 3. Run the RAG Local Tests

```bash
python rag.py --local-test
```

This runs the local RAG regression checks without making Gemini API requests.

### Step 4. Start the FastAPI Server

```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
```

Keep this terminal open while testing the API. Stop the server with `Ctrl+C` when finished.

### Step 5. Open the API Documentation

Visit:

```text
http://127.0.0.1:8000/docs
```

Use Swagger UI to test the health, individual triage, and batch triage endpoints.

## Automated Evaluation

TicketPilot includes a ground-truth evaluation dataset containing twelve fictional support tickets.

### Validate the Dataset Without Processing Tickets

```bash
python evaluate.py --validate-only
```

This checks the evaluation dataset structure without making ticket-processing API calls.

### Run a Small Evaluation

With the API server running:

```bash
python evaluate.py --limit 1
```

### Run the Complete Evaluation

With the API server running:

```bash
python evaluate.py
```

The complete evaluation sends ticket-processing requests through the local API and uses the Gemini-backed agent. It may make external Gemini API requests and incur API usage.

The current run writes its report to `evaluation_report.json`. The preserved Week 4 report is:

`evaluation_report_week4_final_20261222.json`

### Evaluation Metrics

- Category accuracy.
- Tool-call correctness.
- Policy retrieval and citation correctness.
- Escalation accuracy.
- Overall ticket evaluation results.

### Recorded Week 4 Results

The recorded final evaluation on December 22, 2026 reported:

- Dataset size: 12 tickets.
- Passed: 12.
- Failed: 0.
- Category accuracy: 100%.
- Tool correctness: 100%.
- Policy correctness: 100% on the policy-evaluated cases.
- Escalation accuracy: 100%.
- Overall evaluation accuracy: 100%.

All twelve tickets passed the configured evaluation checks. The RAG local regression suite recorded 19/19 tests passed. These results apply to the included demonstration dataset and local tests; they should not be interpreted as a guarantee of accuracy on arbitrary real-world traffic.

## Additional Tests

Run the following local test scripts from the project root:

```bash
python tool_call_test.py
python safety_cap_test.py
python escalation_test.py
python rag.py --local-test
```

The recorded test results for the Week 4 verification were:

- RAG local tests: 19/19 passed.
- Safety-cap tests: 8/8 passed.
- Human-escalation tests: 3/3 passed.

`tool_call_test.py` verifies the structured function-calling integration. Depending on its configuration, it may make a Gemini API request. The RAG local test, safety-cap test, and escalation test are intended to run locally with their test fixtures.

## Security, Limitations, and Data Scope

TicketPilot is an educational and demonstration project. Important limitations include:

- All included customers, orders, tickets, and policies are fictional demonstration data.
- The system does not connect to a real company's order-management platform.
- Order and shipment information comes from local sample data, not live courier tracking.
- Refund eligibility is preliminary demonstration logic. The agent cannot approve, issue, or process actual refunds.
- The tools cannot inspect bank statements, payment gateways, or transaction-level records to independently verify a disputed charge.
- Human escalation creates a simulated local record. It does not contact, notify, or assign a real support employee.
- Policy retrieval is limited to documents available in `policy_docs/`.
- The confidence score is heuristic and is not a calibrated probability.
- Gemini-generated responses require appropriate human review before real-world use.
- The API requires suitable authentication, authorization, monitoring, and deployment controls before production use.
- API credentials must be stored in environment variables or a secure secrets manager.
- The model can still produce incorrect output; evaluation on a small demonstration dataset does not eliminate that risk.

The application executes registered application-defined tools. It does not allow Gemini to execute arbitrary Python code. Never commit `.env`, `.venv/`, actual API credentials, or private logs to version control.

## Potential Future Improvements

- Add persistent database storage for tickets, orders, and review records.
- Develop an authenticated human-review dashboard.
- Integrate with real support platforms and order-management systems.
- Add authentication and authorization to API endpoints.
- Implement production-grade monitoring and observability.
- Calibrate confidence scores using a larger, human-labelled validation dataset.
- Expand automated evaluation with human-reviewed quality labels.
- Add policy version management and richer audit trails.
- Evaluate retrieval quality on larger and more diverse policy-question datasets.
- Introduce production deployment and continuous-integration pipelines.

## Acknowledgements

Developed as part of the **SkillMe AI Engineer Internship**.

This four-week project provided practical experience in:

- Generative AI application development.
- Gemini API integration.
- LLM tool and function calling.
- Multi-tool agent orchestration.
- Retrieval-Augmented Generation.
- Semantic search and embedding generation.
- Backend API development.
- Structured request validation.
- AI application safety and guardrails.
- Automated evaluation and testing.

## Project Objective

TicketPilot explores how language models, structured function calling, semantic retrieval, and application-level safeguards can be combined to build more reliable customer-support workflows.

The project's objective is to create an AI-powered triage system that does more than classify support tickets. It retrieves relevant evidence, generates grounded draft responses, communicates uncertainty honestly, and identifies situations where human review is necessary.

**TicketPilot demonstrates the development of a structured, tool-enabled, policy-grounded AI support workflow over four weeks of engineering work.**

---

**Repository:** <https://github.com/sanskarcoder29/TicketPilot>
