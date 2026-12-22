\# TicketPilot – AI-Powered Support Ticket Triage Agent



TicketPilot is an AI-powered support ticket triage system designed to automate the initial analysis, classification, and routing of customer support requests.



Developed over \*\*four weeks as part of the SkillMe AI Engineer Internship\*\*, this project explores how Large Language Models (LLMs), structured function calling, Retrieval-Augmented Generation (RAG), confidence-based decision-making, and application-level safeguards can work together to support more reliable customer service workflows.



The system uses Google's Gemini API to understand incoming support tickets, execute registered application tools, retrieve relevant policy information, generate evidence-grounded draft responses, and identify cases that require human review.



The project was developed incrementally across four weeks, progressing from an initial tool-calling LLM implementation to a multi-tool support agent, policy-grounded reasoning, and a FastAPI-based service with batch processing and automated evaluation.



\---



\## Project Overview



\*\*Project Name:\*\* TicketPilot



\*\*Project Type:\*\* AI-Powered Support Ticket Triage Agent



\*\*Internship:\*\* SkillMe AI Engineer Internship



\*\*Development Duration:\*\* Four Weeks



\*\*Core AI Model:\*\* Google Gemini



\*\*Embedding Model:\*\* gemini-embedding-001



\*\*Backend Framework:\*\* FastAPI



\*\*Programming Language:\*\* Python



\*\*API Documentation:\*\* Swagger UI / OpenAPI



\*\*Retrieval Architecture:\*\* Retrieval-Augmented Generation (RAG)



\---



\## Key Features



\- AI-powered customer support ticket classification.

\- Gemini-powered tool/function calling.

\- Multi-tool orchestration through a controlled agent workflow.

\- Automated order-status lookup using sample order data.

\- Preliminary refund eligibility checks.

\- Policy document retrieval using semantic similarity.

\- Evidence-grounded draft response generation.

\- Policy source and chunk-level citation tracking.

\- Citation validation.

\- Confidence-based triage decisions.

\- Human-review escalation safeguards.

\- Protection against unsupported actions and tool requests.

\- Bounded tool-calling execution.

\- FastAPI REST API.

\- Individual and batch ticket processing.

\- Request validation using Pydantic.

\- API-level rate limiting.

\- Structured API logging.

\- Automated ground-truth evaluation.

\- RAG regression testing.

\- Embedding caching and reuse.

\- Top-K retrieval sensitivity experiments.



\---



\## Four-Week Development Journey



\### Week 1 – Foundation and First Tool-Calling LLM Integration



The first week focused on understanding how Large Language Models interact with external application functions.



Key implementations:



\- Established the initial TicketPilot project structure.

\- Configured Google Gemini API integration.

\- Implemented the initial tool-calling LLM workflow.

\- Explored how an LLM identifies when an external function is required.

\- Established the foundation for passing structured information between the model and application code.

\- Explored controlled function execution instead of relying exclusively on free-form LLM responses.



\*\*Outcome:\*\* A working foundation for an AI agent capable of interacting with application-defined tools.



\### Week 2 – Multi-Tool Customer Support Triage Agent



The second week focused on developing a multi-tool agent capable of performing several support-related operations.



Five application tools were implemented:



1\. `classify\_ticket\_category`



&#x20;  Classifies incoming support tickets into categories such as billing, shipping, bug, and other.



2\. `lookup\_order\_status`



&#x20;  Retrieves order and shipment information from the local demonstration dataset.



3\. `check\_refund\_eligibility`



&#x20;  Performs preliminary refund-review eligibility checks using the available sample order information and refund rules.



4\. `escalate\_to\_human`



&#x20;  Records cases requiring human review through a simulated escalation workflow.



5\. `search\_policy\_docs`



&#x20;  Searches the available support policy documents for relevant information.



Additional implementations:



\- Multi-tool agent orchestration.

\- Structured tool inputs and outputs.

\- Gemini function-calling integration.

\- Controlled tool execution.

\- A maximum five-round tool-calling safeguard.

\- Batch processing of fictional support tickets during development.

\- Handling of unsupported tool requests.



\*\*Outcome:\*\* TicketPilot evolved from an initial LLM integration into a multi-tool support ticket triage agent.



\### Week 3 – Agent Integration, RAG and Safety Guardrails



The third week focused on improving the reliability of the agent by introducing policy-grounded responses, retrieval, and additional safety controls.



Key implementations:



\- Integrated the existing agent with the policy retrieval workflow.

\- Developed a document-based knowledge retrieval pipeline.

\- Implemented policy document chunking.

\- Generated semantic embeddings for policy chunks.

\- Implemented cosine similarity-based retrieval.

\- Introduced relevance thresholds for accepting retrieved policy information.

\- Added source-aware retrieval ranking.

\- Implemented policy citation extraction.

\- Added source filename and chunk ID references to retrieved evidence.

\- Implemented policy citation validation.

\- Added safeguards against unsupported policy claims.

\- Improved handling of missing or insufficient policy information.

\- Implemented confidence estimation based on primary ticket intent.

\- Introduced confidence-based escalation guardrails.

\- Preserved existing escalation records.

\- Added safeguards against misleading customer-facing responses.

\- Tested retrieval quality and Top-K sensitivity.



The agent was designed to distinguish between information supported by available policy documents and information that cannot be confirmed.



\*\*Outcome:\*\* TicketPilot gained a policy-grounded response-generation workflow with citation validation, confidence estimation, and human-review safeguards.



\### Week 4 – FastAPI, Batch Processing, Logging and Automated Evaluation



The fourth week focused on making TicketPilot accessible through a structured API and validating the complete system.



\#### 1. FastAPI REST API



Implemented a FastAPI backend with the following endpoints:



\*\*GET /health\*\*



Provides an API health check and returns application status and version information.



\*\*POST /triage\*\*



Processes an individual customer support ticket through the existing Gemini agent.



\*\*POST /triage/batch\*\*



Processes up to ten support tickets through the same agent pipeline in a single HTTP request.



\#### 2. Batch Processing



The batch-processing implementation includes:



\- Support for up to ten tickets per batch.

\- Sequential processing through the existing agent pipeline.

\- Per-ticket processing status.

\- Individual ticket latency measurements.

\- Aggregate batch latency.

\- Error information for unsuccessful individual tickets.

\- Continued processing when an individual ticket fails.

\- Controlled Gemini request pacing.

\- API-level rate limiting, with a batch counted as one HTTP request.



\#### 3. Confidence and Escalation



Introduced additional decision-making and review metadata:



\- Confidence score.

\- Confidence calculation method.

\- Triage outcome.

\- Confidence-based escalation guardrails.

\- Human-review escalation records.

\- Preservation of existing escalation information.



The current confidence score uses a weighted primary-intent keyword heuristic. It is not a calibrated probability.



\#### 4. Input Validation and Safety



Implemented:



\- Pydantic request validation.

\- Required-field validation.

\- Structured API error responses.

\- Registered-tool restrictions.

\- Bounded tool execution.

\- Detection and tracking of blocked tool requests.

\- Policy retrieval status tracking.

\- Citation validation status tracking.

\- Safety-cap status reporting.



\#### 5. Logging and Operational Controls



Implemented structured API logging to:



`logs/triage\_api.log`



The logging workflow records operational information such as:



\- Ticket identifier.

\- Ticket category.

\- Tools called.

\- Confidence score.

\- Triage outcome.

\- Request timestamps.



Additional rate-limit testing verified that the configured limit is enforced and that excess requests receive HTTP 429 responses.



\#### 6. Automated Evaluation Framework



Created a dedicated evaluation system using a ground-truth dataset containing twelve fictional support tickets.



The evaluator assesses:



\- Ticket category accuracy.

\- Tool-call correctness.

\- Policy retrieval and citation correctness.

\- Escalation accuracy.

\- Overall ticket evaluation results.



It also generates a machine-readable evaluation report.



\*\*Outcome:\*\* TicketPilot became an API-accessible, batch-capable, and automatically evaluated AI support ticket triage system.



\---



\## System Architecture



The application follows a modular architecture that separates API handling, agent orchestration, tool execution, policy retrieval, and evaluation.



\### Main Components



\*\*1. API Layer\*\*



Responsible for accepting incoming requests, validating their structure, invoking the agent, and returning structured responses.



\*\*2. Agent Orchestrator\*\*



Coordinates Gemini interactions, registered tool execution, multi-step reasoning, and final response generation.



\*\*3. Tool Layer\*\*



Contains the five application-defined functions used for ticket classification, order lookup, preliminary refund checks, policy retrieval, and human-review escalation.



\*\*4. RAG Layer\*\*



Processes policy documents, creates text chunks, generates and stores embeddings, retrieves relevant evidence, and produces citation metadata.



\*\*5. Policy Knowledge Base\*\*



Contains fictional demonstration policies covering billing, escalation, refunds, returns, and shipping.



\*\*6. Evaluation Layer\*\*



Compares actual agent outputs against expected ticket categories, tools, policy sources, and escalation requirements.



\### Processing Workflow



1\. A customer support ticket is submitted.

2\. The API validates the request.

3\. The agent analyzes the ticket using Gemini.

4\. The agent selects and executes registered tools when required.

5\. The RAG component retrieves relevant policy evidence when necessary.

6\. Retrieved evidence is validated and associated with citations.

7\. Confidence and escalation safeguards are applied.

8\. The agent generates a structured triage result and draft reply.

9\. The API returns the result and records operational logs.



\---



\## Retrieval-Augmented Generation (RAG)



TicketPilot uses a document-based RAG pipeline to improve the factual grounding of policy-related responses.



\### Policy Documents



The demonstration knowledge base includes:



\- `billing\_policy.txt`

\- `escalation\_policy.txt`

\- `refund\_policy.txt`

\- `returns\_policy.txt`

\- `shipping\_policy.txt`



\### Retrieval Pipeline



1\. Policy documents are loaded from the policy directory.

2\. Documents are divided into manageable text chunks.

3\. Each chunk is assigned a stable source and chunk identifier.

4\. Gemini generates semantic embeddings.

5\. Embeddings are stored in `policy\_embeddings.json`.

6\. Incoming policy queries are converted into embeddings.

7\. Cosine similarity is used to identify relevant policy chunks.

8\. Relevance thresholds are applied to filter weak matches.

9\. Preferred-source ranking is applied without bypassing the relevance threshold.

10\. Retrieved evidence is returned with source and citation metadata.



\### Embedding Optimization



TicketPilot implements content-hash-based embedding caching.



This allows unchanged policy chunks to reuse their existing embeddings rather than generating new embeddings unnecessarily.



The indexing implementation also reports the number of reused embeddings and newly generated embeddings.



\### Citation Validation



Retrieved policy citations contain:



\- Source filename.

\- Chunk ID.

\- Similarity score.



The system validates citations before treating them as evidence for policy-related responses.



If sufficient evidence is unavailable, the agent should communicate that the policy cannot be confirmed rather than inventing a policy rule.



\---



\## API Reference



The API runs locally by default.



Base URL:



`http://127.0.0.1:8000`



Interactive Swagger documentation:



`http://127.0.0.1:8000/docs`



OpenAPI specification:



`http://127.0.0.1:8000/openapi.json`



\### Individual Ticket Processing



Endpoint:



`POST /triage`



Example request:



```json

{

&#x20; "ticket\_id": "DEMO-001",

&#x20; "subject": "Delayed shipment",

&#x20; "body": "My shipment is delayed. Please check the delivery status.",

&#x20; "customer\_email": "demo@example.test",

&#x20; "order\_id": "E567"

}

```



The response includes:



\- Ticket ID.

\- Predicted category.

\- Draft customer reply.

\- Tools used.

\- Blocked tool requests.

\- Human escalation records.

\- Policy retrieval status.

\- Policy citations.

\- Citation validation status.

\- Safety-cap status.

\- Category fallback status.

\- Confidence score and calculation method.

\- Final triage outcome.



\### Batch Ticket Processing



Endpoint:



`POST /triage/batch`



Example request:



```json

{

&#x20; "tickets": \[

&#x20;   {

&#x20;     "ticket\_id": "BATCH-001",

&#x20;     "subject": "Delayed shipment",

&#x20;     "body": "My shipment is delayed. Please check the delivery status.",

&#x20;     "customer\_email": "demo@example.test",

&#x20;     "order\_id": "E567"

&#x20;   },

&#x20;   {

&#x20;     "ticket\_id": "BATCH-002",

&#x20;     "subject": "Application crash",

&#x20;     "body": "My application crashes whenever I open order history.",

&#x20;     "customer\_email": "demo@example.test",

&#x20;     "order\_id": null

&#x20;   }

&#x20; ]

}

```



The batch response includes:



\- Total number of tickets.

\- Number of successful tickets.

\- Number of failed tickets.

\- Total batch latency.

\- Individual ticket processing results.

\- Per-ticket latency.

\- Individual error information where applicable.



\### Health Check



Endpoint:



`GET /health`



Returns the API health status, application name, and version.



\---



\## Technology Stack



\*\*Programming Language\*\*

\- Python



\*\*Generative AI\*\*

\- Google Gemini API

\- Google Gen AI SDK



\*\*Backend\*\*

\- FastAPI

\- Uvicorn

\- Pydantic



\*\*Retrieval and Embeddings\*\*

\- Retrieval-Augmented Generation

\- Gemini Embeddings

\- Cosine Similarity

\- Content-hash-based embedding caching



\*\*API Documentation\*\*

\- Swagger UI

\- OpenAPI



\*\*Configuration\*\*

\- Python-dotenv

\- Environment variables



\*\*Testing and Evaluation\*\*

\- Python-based regression tests

\- Ground-truth evaluation dataset

\- Automated evaluation reports



\---



\## Project Structure



The main project files are organized as follows:



```text

TicketPilot/

│

├── agent.py

├── api.py

├── main.py

├── tools.py

├── escalation.py

├── rag.py

├── create\_policy\_docs.py

│

├── policy\_docs/

│   ├── billing\_policy.txt

│   ├── escalation\_policy.txt

│   ├── refund\_policy.txt

│   ├── returns\_policy.txt

│   └── shipping\_policy.txt

│

├── policy\_embeddings.json

│

├── eval\_tickets.json

├── evaluate.py

│

├── escalation\_test.py

├── safety\_cap\_test.py

├── tool\_call\_test.py

├── unknown\_policy\_end\_to\_end\_test.py

├── week3\_rag\_integration\_test.py

├── top\_k\_sensitivity\_test.py

├── top\_k\_sensitivity\_results.json

│

├── requirements.txt

├── .gitignore

├── .env.example

├── README.md

│

└── logs/

&#x20;   └── triage\_api.log

```



The `logs/` directory is generated locally when the application runs. Backup folders, virtual environments, local secrets, and intermediate evaluation reports are not part of the intended public project structure.



\---



\## Installation and Setup



\### Prerequisites



\- Python installed on your system.

\- A Google Gemini API key.

\- Git.

\- Internet connectivity for Gemini API and embedding requests.



\### 1. Clone the Repository



```bash

git clone <YOUR\_GITHUB\_REPOSITORY\_URL>

cd TicketPilot

```



\### 2. Create a Virtual Environment



Windows:



```bat

python -m venv .venv

.venv\\Scripts\\activate

```



\### 3. Install Dependencies



```bash

python -m pip install -r requirements.txt

```



\### 4. Configure Environment Variables



Create a `.env` file in the project root directory.



Add:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key

```



Replace the placeholder with your own Gemini API key.



Never commit your real API key to GitHub.



\---



\## Running the Project



\### Step 1. Generate Policy Documents



```bash

python create\_policy\_docs.py

```



This generates the demonstration policy documents used by the RAG pipeline.



\### Step 2. Build the Policy Embedding Index



```bash

python rag.py --index

```



This creates or updates the local policy embedding index.



The operation may make external Gemini embedding API requests for new or modified policy chunks.



\### Step 3. Run RAG Local Tests



```bash

python rag.py --local-test

```



This runs the local RAG regression tests without requiring live Gemini API requests.



\### Step 4. Start the FastAPI Server



```bash

python -m uvicorn api:app --host 127.0.0.1 --port 8000

```



\### Step 5. Access the API



Open:



`http://127.0.0.1:8000/docs`



Use the Swagger interface to test the individual and batch ticket endpoints.



\---



\## Automated Evaluation



TicketPilot includes an automated evaluation framework that tests the agent against a twelve-ticket ground-truth dataset.



\### Validate the Dataset



```bash

python evaluate.py --validate-only

```



This validates the evaluation dataset without making ticket-processing API calls.



\### Run a Single-Ticket Evaluation



```bash

python evaluate.py --limit 1

```



\### Run the Complete Evaluation



```bash

python evaluate.py

```



The evaluation uses the running local API and makes live Gemini requests through the agent.



The evaluation results are saved in:



`evaluation\_report.json`



The final preserved Week 4 result is:



`evaluation\_report\_week4\_final\_20261222.json`



\### Evaluation Metrics



\- Category accuracy.

\- Tool correctness.

\- Policy retrieval and citation correctness.

\- Escalation accuracy.

\- Overall evaluation accuracy.



\### Recorded Week 4 Results



The final recorded evaluation on December 22, 2026 produced the following results:



\*\*Dataset Size:\*\* 12 tickets



\*\*Passed:\*\* 12



\*\*Failed:\*\* 0



\*\*Category Accuracy:\*\* 100%



\*\*Tool Correctness:\*\* 100%



\*\*Policy Correctness:\*\* 100%



\*\*Escalation Accuracy:\*\* 100%



\*\*Overall Evaluation Accuracy:\*\* 100%



All twelve evaluation tickets passed the configured evaluation checks.



The RAG local regression suite also recorded:



\*\*19/19 tests passed.\*\*



These results describe performance on the included demonstration dataset and local regression tests. They should not be interpreted as a guarantee of accuracy on arbitrary real-world customer support traffic.



\---



\## Security, Limitations, and Data Scope



TicketPilot is an educational and demonstration project.



The following limitations are important:



\- All included customers, orders, tickets, and policies are fictional demonstration data.

\- The system does not connect to a real company's order management platform.

\- Order and shipment information comes from local sample data, not live courier tracking.

\- Refund eligibility is preliminary demonstration logic. The agent cannot approve, issue, or process actual refunds.

\- The tools cannot inspect bank statements, payment gateways, or transaction-level records to independently verify disputed charges.

\- Human escalation records are simulated locally. They do not contact, notify, or assign an actual support employee.

\- The policy retrieval pipeline is limited to documents available in `policy\_docs/`.

\- The confidence score is heuristic and is not a calibrated probability.

\- Gemini-generated responses require appropriate review before any real-world use.

\- The API requires suitable operational security, authentication, and deployment controls before production use.

\- API credentials must be stored in environment variables or a secure secrets manager.



Never commit `.env`, `.venv/`, or actual API credentials to version control.



The project uses application-defined registered tools rather than allowing the model to execute arbitrary Python code.



\---



\## Potential Future Improvements



\- Add persistent database storage for tickets, orders, and review records.

\- Develop an authenticated human-review dashboard.

\- Introduce real support-platform integrations.

\- Add authentication and authorization to API endpoints.

\- Implement production-grade monitoring and observability.

\- Introduce calibrated confidence estimation using labeled validation data.

\- Expand automated evaluation with human-reviewed quality labels.

\- Add policy version management and richer audit trails.

\- Improve retrieval quality using larger and more diverse policy datasets.

\- Introduce production deployment and continuous integration pipelines.



\---



\## Acknowledgements



Developed as part of the \*\*SkillMe AI Engineer Internship\*\*.



This four-week project provided practical experience in:



\- Generative AI application development.

\- Gemini API integration.

\- LLM tool and function calling.

\- Multi-agent workflow orchestration.

\- Retrieval-Augmented Generation.

\- Semantic search and embedding generation.

\- Backend API development.

\- Structured request validation.

\- AI application safety and guardrails.

\- Automated evaluation and testing.



\---



\## Project Objective



TicketPilot explores how language models, structured function calling, semantic retrieval, and application-level safeguards can be combined to build more reliable customer support workflows.



The project's central objective is to create an AI-powered triage system that does more than classify support tickets. It aims to retrieve relevant evidence, generate grounded draft responses, communicate uncertainty honestly, and identify situations where human review is necessary.



\*\*TicketPilot demonstrates the development of a structured, tool-enabled, policy-grounded AI support workflow across four weeks of engineering work.\*\*
