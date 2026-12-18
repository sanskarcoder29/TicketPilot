# TicketPilot - AI-Powered Support Ticket Triage Agent

TicketPilot is a Python-based customer-support triage prototype that combines Google's Gemini API, application-controlled function calling, and retrieval-augmented generation (RAG). It classifies support requests, retrieves relevant order and policy context, and drafts customer-facing responses grounded in the available demonstration data.

The application keeps tool execution under Python control. Gemini can request registered tools, but the application validates and executes those tools, checks the returned evidence, and records the resulting workflow.

> **Project scope:** TicketPilot is a learning and demonstration prototype. Its tickets, orders, and policy documents are fictional. It is not connected to a production commerce platform, payment processor, shipping provider, or live customer-support queue.

## Features

- Multi-round Gemini function calling with application-side tool execution.
- Support-ticket classification into `billing`, `shipping`, `bug`, or `other`.
- Lookup of fictional order and shipment records.
- Simulated refund-review eligibility checks.
- Retrieval of policy evidence from a local text knowledge base.
- SHA-256 content hashes and a JSON embedding cache to reuse unchanged policy embeddings.
- Cosine-similarity search through the `search_policy_docs` tool.
- Policy-grounded response drafting with source-file and chunk-level citations.
- A retrieval guard for policy-related replies and an honest fallback when the knowledge base cannot confirm a rule.
- Citation validation to check that cited sources correspond to retrieved evidence.
- Simulated human-review escalation for cases that require additional investigation.
- A five-round tool-calling limit, request pacing, and bounded retries for selected transient API errors.
- Local regression tests for RAG, policy handling, escalation, and tool-calling safety.
- A `top_k=1` versus `top_k=3` sensitivity experiment on three sample tickets.

## Architecture

### Ticket-triage workflow

```text
Support ticket
      |
      v
Ticket validation and agent instructions
      |
      v
Gemini function-calling loop
      |
      +--> classify_ticket_category
      +--> lookup_order_status
      +--> check_refund_eligibility
      +--> search_policy_docs
      +--> escalate_to_human
      |
      v
Application validates and executes registered tools
      |
      v
Structured tool results returned to Gemini
      |
      v
Policy and citation checks
      |
      v
Customer-response draft and structured ticket result
      |
      v
triage_results.json
```

### Policy knowledge base and RAG workflow

The policy knowledge base currently contains five fictional plain-text documents:

- `refund_policy.txt`
- `shipping_policy.txt`
- `returns_policy.txt`
- `billing_policy.txt`
- `escalation_policy.txt`

The RAG pipeline works as follows:

1. Read the policy text files from `policy_docs/`.
2. Split the text into manageable chunks using the chunking function in `rag.py`.
3. Calculate a SHA-256 hash for each chunk.
4. Generate an embedding for a chunk when its hash is not already present in the cache.
5. Store and reuse embeddings in `policy_embeddings.json`.
6. Embed a search query and rank the policy chunks using cosine similarity.
7. Return the most relevant chunks, their source filenames, chunk IDs, and similarity scores through `search_policy_docs`.
8. Ground policy-related response claims in the retrieved text and record the source citations.

The current implementation uses `gemini-embedding-001` for embeddings. The retrieval configuration includes a minimum similarity threshold; a result below that threshold is treated as insufficient evidence rather than as confirmation of a policy.

### Policy-grounding safeguards

The agent is instructed to retrieve policy evidence before drafting a response that makes a policy claim, such as a refund condition or delivery deadline. An application-level guard also handles an attempted response that lacks required policy retrieval by invoking the registered retrieval tool before finalization.

The response and citation checks are designed to:

- Use retrieved policy text rather than model assumptions for policy claims.
- Cite the source filename and chunk ID used in the response.
- Avoid treating a retrieved chunk as proof when its content does not answer the question.
- State that a policy cannot be confirmed when no sufficiently relevant document is found.
- Avoid claiming that preliminary refund-review eligibility means a refund has been approved, issued, or processed.

## Registered Tools

The agent exposes the following application-defined tools. Python code performs the actual execution.

### `classify_ticket_category(text: str)`

Classifies ticket text into `billing`, `shipping`, `bug`, or `other` using keyword-based rules.

### `lookup_order_status(order_id: str)`

Retrieves a fictional order record from the local demonstration order dataset. Records can include product information, shipment status, an estimated delivery date, and a tracking number. Unknown identifiers return a structured not-found result.

### `check_refund_eligibility(order_id: str)`

Checks preliminary refund-review eligibility using the demonstration order status. This is not a refund approval or transaction. It cannot inspect payment records or verify duplicate charges.

### `search_policy_docs(query: str, top_k: int = 3)`

Searches the policy knowledge base and returns the most relevant chunks with source metadata and similarity scores. The agent uses this tool to ground policy-related responses.

### `escalate_to_human(reason: str)`

Creates a simulated local human-review record for a ticket that requires further investigation. It does not contact, notify, or assign a real person.

## Repository Structure

```text
TicketPilot/
|-- agent.py                          # Multi-round Gemini triage agent
|-- tools.py                          # Registered tools and tool dispatch
|-- escalation.py                     # Simulated human-review escalation
|-- main.py                            # Demonstration order lookup data
|-- rag.py                              # Chunking, embeddings, cache, and retrieval
|-- create_policy_docs.py               # Creates the demonstration policy documents
|-- tickets.json                        # Fictional support-ticket dataset
|-- triage_results.json                 # Saved ticket-processing results
|-- policy_docs/
|   |-- billing_policy.txt
|   |-- escalation_policy.txt
|   |-- refund_policy.txt
|   |-- returns_policy.txt
|   |-- shipping_policy.txt
|-- policy_embeddings.json              # Cached policy-chunk embeddings
|-- top_k_sensitivity_test.py           # Top-K experiment and local checks
|-- top_k_sensitivity_results.json      # Saved Top-K comparison results
|-- week3_rag_integration_test.py       # RAG and agent integration tests
|-- unknown_policy_end_to_end_test.py   # Unknown-policy regression test
|-- escalation_test.py                  # Escalation tests
|-- safety_cap_test.py                  # Five-round safety-cap tests
|-- tool_call_test.py                   # Standalone Gemini function-calling test
|-- requirements.txt                    # Python dependencies
|-- .env.example                        # Environment-variable template
|-- .gitignore                          # Files excluded from version control
|-- README.md                            # Project documentation
```

Local-only files such as `.env/` credentials and `.venv/` are not part of the repository. Generated result files may change after each run.

## Technology Stack

- **Python** - application logic, validation, tool execution, and tests.
- **Google Gemini API** - ticket reasoning, tool selection, and response drafting.
- **Google Gen AI Python SDK** (`google-genai`) - Gemini API integration.
- **Gemini embeddings** - vector representations of policy chunks and search queries.
- **Retrieval-Augmented Generation** - policy evidence retrieval and grounded response generation.
- **JSON** - ticket input, embedding cache, tool results, and experiment output.
- **python-dotenv** - loading API credentials from a local environment file.
- **Git and GitHub** - source control and repository hosting.

The configured generation model used in the current implementation is `gemini-3.5-flash-lite`. Model names and API availability are controlled by the configuration in the source code and the provider.

## Installation and Configuration

### Prerequisites

- Python 3.11 or newer.
- pip.
- Git.
- A Google AI Studio API key.
- Internet access for Gemini API and embedding requests.

### 1. Clone the repository

```bash
git clone https://github.com/sanskarcoder29/TicketPilot.git
cd TicketPilot
```

### 2. Create and activate a virtual environment

Windows Command Prompt:

```bat
python -m venv .venv
call .venv\Scripts\activate.bat
```

macOS or Linux:

```bash
python -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Configure the API key

Create a local `.env` file from the example:

Windows Command Prompt:

```bat
copy .env.example .env
```

macOS or Linux:

```bash
cp .env.example .env
```

Add your Google AI Studio key to `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
```

Never hard-code an API key in source files or commit the real `.env` file. Create or manage an API key through [Google AI Studio](https://aistudio.google.com/apikey).

## Running TicketPilot

Run commands from the repository root with the virtual environment activated.

### Validate the ticket dataset

```bash
python agent.py --validate-only
```

This checks the local ticket dataset and does not make a Gemini API request.

### Create or regenerate the policy documents

```bash
python create_policy_docs.py
```

This creates the five fictional policy text files under `policy_docs/`.

### Build or refresh the policy embedding index

```bash
python rag.py --index
```

The indexer reuses cached vectors for unchanged chunks and generates embeddings only for chunks that are new or have changed. This command can make Gemini embedding API requests when new embeddings are required.

### Search the policy knowledge base

```bash
python rag.py --search "What is the refund review window?" --top-k 3
```

This command embeds the query and retrieves the most similar policy chunks. It can make a Gemini embedding API request for the query.

### Run all sample tickets

```bash
python agent.py
```

This processes the sample tickets in `tickets.json`, executes registered tools as requested, drafts responses, and saves structured results to `triage_results.json`. It makes Gemini API requests.

### Process selected tickets

```bash
python agent.py --ticket-ids "TKT-1007,TKT-1008,TKT-1012"
```

Replace the identifiers with ticket IDs from `tickets.json`. This command makes Gemini API requests for the selected tickets.

## Testing and Experiments

The following checks are intended to run from the repository root. Local tests use deterministic or mocked inputs where indicated and do not require Gemini generation requests.

### Python syntax check

```bash
python -m py_compile agent.py tools.py escalation.py rag.py top_k_sensitivity_test.py week3_rag_integration_test.py unknown_policy_end_to_end_test.py escalation_test.py safety_cap_test.py
```

### RAG unit tests

```bash
python rag.py --local-test
```

Checks chunking, chunk validation, SHA-256 hashing, cosine similarity, vector dimensions, and invalid search parameters.

### RAG integration tests

```bash
python week3_rag_integration_test.py
```

Exercises the RAG tool and its integration with the ticket agent, including policy retrieval and citation-related safeguards.

### Unknown-policy end-to-end test

```bash
python unknown_policy_end_to_end_test.py
```

Uses mocked model responses and mocked retrieval results to check that an unsupported policy question receives an honest cannot-confirm response. This test does not make external API calls.

### Top-K local tests

```bash
python top_k_sensitivity_test.py --local-test
```

Checks retrieval ordering and scenario-specific response-quality rules without Gemini API calls.

### Re-score the saved Top-K experiment

```bash
python top_k_sensitivity_test.py --rescore-existing
```

Recalculates heuristic scores for the saved replies in `top_k_sensitivity_results.json`. It does not regenerate the replies or make Gemini API calls.

### Run the Top-K sensitivity experiment

```bash
python top_k_sensitivity_test.py
```

Compares `top_k=1` and `top_k=3` for three selected tickets. The live experiment makes query-embedding and response-generation API requests.

In the recorded sample experiment, TKT-1007, TKT-1008, and TKT-1012 each received 4/4 heuristic checks at both settings, with a score difference of zero. This is a small, scenario-specific comparison; the heuristic rubric is not a substitute for human evaluation and does not establish that either setting is universally better.

### Human-escalation tests

```bash
python escalation_test.py
```

Checks escalation tool registration, reason validation, and duplicate-record prevention.

### Five-round safety-cap tests

```bash
python safety_cap_test.py
```

Checks that tool execution stops at the configured five-round limit and that the agent requests a final response without executing another tool call.

### Ticket dataset validation

```bash
python agent.py --validate-only
```

Checks the sample dataset locally without making Gemini API requests.

## Result Files

- `triage_results.json` stores the most recent ticket-processing results, including categories, executed tools, policy retrieval metadata, citations, escalation records, and draft replies.
- `policy_embeddings.json` stores the policy chunk embeddings keyed by content hash so unchanged policy text can reuse its vectors.
- `top_k_sensitivity_results.json` stores the paired retrieval results, generated drafts, heuristic checks, and score comparisons for the Top-K experiment.

These files represent demonstration and experiment data. Their contents can change when the corresponding scripts are run again.

## Security, Limitations, and Data Scope

- Keep the real Gemini API key in `.env`; never commit it or paste it into public logs.
- Keep `.env` and `.venv/` out of version control.
- The agent can execute only registered application-defined tools; it cannot execute arbitrary Python code through function calling.
- All included tickets, orders, customer details, and policy documents are fictional demonstration data.
- Policy retrieval is limited to the documents present in `policy_docs/`. If the available documents do not support an answer, the agent should say that the policy cannot be confirmed.
- Refund-review eligibility is preliminary demonstration logic. It does not approve, issue, or process a refund.
- The tools cannot inspect bank statements, payment gateways, or transaction-level records to verify a duplicate charge.
- Human escalation creates a local simulated record only. It does not contact or notify a real support representative.
- Order and shipment information comes from local sample data; it is not live tracking information.
- Gemini responses and heuristic scores require appropriate human review before any real-world use.

## Potential Future Improvements

- Add a persistent database for tickets, orders, and review records.
- Add an authenticated review interface for human support workflows.
- Expose ticket triage through a documented service API and user interface.
- Expand automated evaluation with curated reference answers and human-reviewed quality labels.
- Add retrieval monitoring, policy version management, and richer audit trails.
- Evaluate retrieval quality on a larger and more diverse policy-question dataset.

## Project Objective

TicketPilot explores how language models, structured function calling, retrieval, and application-level safeguards can be combined to support more traceable customer-service workflows. Its focus is controlled tool execution, evidence-grounded responses, honest handling of missing information, and clear boundaries around actions that require human review.
