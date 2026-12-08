\# TicketPilot – AI-Powered Support Ticket Triage Agent



TicketPilot is an AI-powered customer support assistant designed to demonstrate how Large Language Models (LLMs) can interact with external tools to retrieve information and generate accurate, context-aware responses.



The application uses Google's Gemini API and Python-based function calling to process customer queries, retrieve order information from a simulated database, and generate natural-language responses based on actual tool results.



\## Overview



Traditional chatbots primarily generate responses from their language model knowledge. TicketPilot demonstrates a more reliable approach by allowing the model to request specific Python functions when external information is needed.



Instead of guessing an order's status, the system identifies the appropriate function, executes it locally, retrieves the relevant information, and passes the result back to the model.



This approach establishes the foundation for building intelligent, tool-enabled customer support agents.



\## Key Features



\- \*\*LLM Integration:\*\* Integrates Google's Gemini API for natural-language understanding and response generation.

\- \*\*Manual Function Calling:\*\* Allows Gemini to request predefined Python functions based on customer queries.

\- \*\*Order Status Lookup:\*\* Retrieves order information using a custom Python function.

\- \*\*Simulated Order Database:\*\* Includes six fictional customer order records with different shipping statuses.

\- \*\*Tool Execution:\*\* Extracts function names and arguments from model responses and executes the corresponding Python functions locally.

\- \*\*Context-Aware Responses:\*\* Returns tool execution results to Gemini to generate informative customer responses.

\- \*\*Unknown Order Detection:\*\* Identifies unavailable order IDs and communicates the result honestly.

\- \*\*Input Validation:\*\* Handles empty order IDs, whitespace, and case variations.

\- \*\*Raw Response Inspection:\*\* Displays structured API responses for debugging and understanding function-calling behaviour.

\- \*\*Local Testing:\*\* Includes automated tests for validating the order lookup functionality.

\- \*\*Secure Configuration:\*\* Uses environment variables to protect API credentials.



\## System Architecture



TicketPilot follows a manual tool-calling workflow.



```text

&#x20;            Customer Query

&#x20;                  |

&#x20;                  v

&#x20;          Gemini API Request

&#x20;                  |

&#x20;                  v

&#x20;         Function Call Decision

&#x20;                  |

&#x20;                  v

&#x20;      lookup\_order\_status(order\_id)

&#x20;                  |

&#x20;                  v

&#x20;       Python Order Lookup Function

&#x20;                  |

&#x20;                  v

&#x20;        Simulated Order Database

&#x20;                  |

&#x20;                  v

&#x20;           Tool Execution Result

&#x20;                  |

&#x20;                  v

&#x20;         Gemini API Response

&#x20;                  |

&#x20;                  v

&#x20;       Final Customer Response

```



\### Workflow Explanation



1\. The customer submits an order-related query.

2\. The application forwards the query and function declaration to Gemini.

3\. Gemini identifies and requests the appropriate Python function.

4\. The application extracts the function name and arguments.

5\. The corresponding Python function executes locally.

6\. The function result is returned to Gemini.

7\. Gemini generates a natural-language response using the retrieved information.



Function execution is handled by the application rather than allowing the model to execute arbitrary code.



\## Technology Stack



| Technology | Purpose |

|---|---|

| Python | Core application development |

| Google Gemini API | Language understanding and response generation |

| Google Gen AI SDK | Gemini API integration |

| Function Calling | Connecting LLM requests with Python functions |

| JSON | Function schemas and structured tool responses |

| python-dotenv | Environment variable management |

| Git | Version control |

| GitHub | Source code hosting |



\### AI Model



`gemini-3.5-flash-lite`



\## Project Structure



```text

TicketPilot/

│

├── main.py                 # Main application

├── tool\_call\_test.py       # Standalone function-calling test

├── requirements.txt        # Python dependencies

├── .env.example            # Environment configuration template

├── .gitignore              # Git exclusion rules

└── README.md               # Project documentation

```



The actual `.env` file and `.venv` directory are maintained locally and excluded from version control.



\## Demonstration Database



The application currently uses an in-memory database containing six fictional orders.



| Order ID | Product | Status |

|---|---|---|

| A123 | Wireless Headphones | Shipped |

| B456 | Mechanical Keyboard | Delivered |

| C789 | Wireless Mouse | Processing |

| D234 | Laptop Stand | Out for Delivery |

| E567 | USB-C Hub | Delayed |

| F890 | Bluetooth Speaker | Cancelled |



These records are intended for demonstration and testing purposes. The application is not connected to a real e-commerce platform or shipping provider.



\## Installation and Setup



\### Prerequisites



\- Python 3.11 or newer

\- Git

\- Google AI Studio API key

\- Internet connection



\### 1. Clone the repository



```bash

git clone YOUR\_REPOSITORY\_URL

cd TicketPilot

```



\### 2. Create a virtual environment



```bash

python -m venv .venv

```



\### 3. Activate the environment



For Windows CMD:



```bat

call .venv\\Scripts\\activate.bat

```



\### 4. Install dependencies



```bash

python -m pip install -r requirements.txt

```



\### 5. Configure the API key



Create a `.env` file in the project root directory.



Add the following configuration:



```env

GEMINI\_API\_KEY=your\_gemini\_api\_key\_here

```



Generate your API key through \[Google AI Studio](https://aistudio.google.com/apikey).



Never commit your actual API key to GitHub.



\### 6. Run the application



```bash

python main.py

```



Enter an order-related question when prompted.



Example:



```text

What's the status of order A123?

```



The application will retrieve the order information through the Python lookup function and generate a response using Gemini.



\## Testing



\### Run local tests



```bash

python main.py --self-test

```



The local test suite validates:



\- Successful lookup of known orders.

\- Case-insensitive order ID handling.

\- Unknown order detection.

\- Empty order ID validation.

\- Whitespace handling.



\### Test function calling independently



```bash

python tool\_call\_test.py

```



This verifies that Gemini can generate a structured function call with the expected function name and arguments.



\### Integration testing



Run the application using:



```bash

python main.py

```



Test with the following queries:



\*\*Known order:\*\*



```text

What's the status of order A123?

```



Expected behaviour: The application retrieves the corresponding order record and generates a response containing its actual status.



\*\*Unknown order:\*\*



```text

Can you check order Z999?

```



Expected behaviour: The application identifies that the order does not exist in the demonstration database and communicates this honestly.



\## Security Considerations



\- API credentials are loaded from environment variables.

\- The `.env` file is excluded through `.gitignore`.

\- Virtual environment files are excluded from version control.

\- API keys must never be committed to public repositories.

\- Function execution is restricted to predefined application functions.

\- Customer-facing responses use retrieved tool results rather than invented order information.



\## Current Scope



The current implementation demonstrates the core tool-calling mechanism through an order status lookup workflow.



The order database is currently simulated and stored in memory. Order information is not persistent, and no external shipping or customer management service is integrated.



\## Future Enhancements



\- Multi-tool customer support workflows.

\- AI-powered ticket classification and prioritization.

\- Retrieval-Augmented Generation (RAG) for knowledge-based responses.

\- Policy-grounded response generation.

\- FastAPI-based service integration.

\- Evaluation metrics and response quality assessment.

\- Guardrails and escalation handling.

\- Persistent database integration.



\## Project Objective



The objective of TicketPilot is to explore the practical application of Large Language Models, function calling, and retrieval-based systems in building more reliable and useful AI-powered customer support solutions.



\---



\*\*TicketPilot – Making Customer Support Smarter with AI.\*\*
