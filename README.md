# TicketPilot – AI-Powered Support Ticket Triage Agent

An intelligent customer support assistant exploring the power of Large Language Models, function calling, and context-aware information retrieval to deliver accurate and reliable customer responses.

TicketPilot integrates Google's Gemini API with Python-based tool execution, enabling an LLM to request application-defined functions, retrieve structured information, and generate responses grounded in actual tool results.

## Overview

Traditional chatbots primarily generate responses using information learned during model training. However, customer support applications frequently require access to external and up-to-date information.

TicketPilot demonstrates how Large Language Models can interact with external application functions rather than relying entirely on generated text.

When a customer asks about an order, Gemini requests the appropriate Python function. The application executes that function against a simulated order database and returns the retrieved information to Gemini for natural-language response generation.

The current implementation focuses on the foundational tool-calling workflow through an order status lookup prototype.

## Key Features

- Gemini API integration for natural-language processing and response generation.
- Manual LLM function calling with structured function declarations.
- Python-based order lookup and tool execution.
- Simulated database containing six fictional customer orders.
- Structured extraction of function names and arguments.
- Controlled execution of predefined application functions.
- Function result submission back to the language model.
- Context-aware customer response generation.
- Unknown order detection and honest error reporting.
- Input validation, including empty values, whitespace, and case variations.
- Raw API response inspection for debugging and transparency.
- Local automated testing without consuming API quota.
- Secure API key management using environment variables.

## System Architecture

TicketPilot follows a manual function-calling architecture.

    Customer Query
          |
          v
    Gemini API Request
          |
          v
    Function Declaration and Schema
          |
          v
    Gemini Function Call
          |
          v
    Python Tool Execution
          |
          v
    Simulated Order Database
          |
          v
    Structured Function Result
          |
          v
    Gemini API Follow-up Request
          |
          v
    Final Customer Response

## How It Works

1. The customer submits an order-related question.
2. The application sends the question and available function declaration to Gemini.
3. Gemini generates a structured function call containing the requested function name and arguments.
4. The application extracts and validates the function request.
5. The corresponding Python function executes locally.
6. The application sends the function result back to Gemini.
7. Gemini generates a natural-language response using the retrieved information.

Function execution is handled by the application. The language model does not execute arbitrary Python code.

For this single-tool demonstration, function calling is configured in ANY mode, requiring a function call for each submitted query.

## Technology Stack

- Python 3.11 or newer – Core application development.
- Google Gemini API – Language understanding and response generation.
- Google Gen AI Python SDK – Gemini API integration.
- Function Calling – Structured communication between the LLM and application functions.
- JSON – Function schemas, arguments, and structured tool responses.
- python-dotenv – Environment variable management.
- Git – Version control.
- GitHub – Source code hosting.

### AI Model

gemini-3.5-flash-lite

## Core Python Function

The main application implements the following tool:

    lookup_order_status(order_id: str) -> dict

The function accepts an order identifier and retrieves its corresponding record from the simulated database.

For an existing order, it returns:

- Order ID
- Product name
- Shipping status
- Estimated delivery date
- Tracking number

For an unavailable order ID, it returns a structured not-found response instead of generating fictional order information.

## Demonstration Database

The application currently uses an in-memory database containing six fictional customer orders.

### Sample Orders

- A123 – Wireless Headphones – Shipped
- B456 – Mechanical Keyboard – Delivered
- C789 – Wireless Mouse – Processing
- D234 – Laptop Stand – Out for Delivery
- E567 – USB-C Hub – Delayed
- F890 – Bluetooth Speaker – Cancelled

These records are intended exclusively for demonstration and testing. The application is not connected to a real e-commerce platform or shipping provider.

## Project Structure

    TicketPilot/
    |
    |-- main.py
    |-- tool_call_test.py
    |-- requirements.txt
    |-- .env.example
    |-- .gitignore
    |-- README.md
    |
    |-- .env                  Local configuration
    |-- .venv/                Virtual environment

The actual .env file and .venv directory are maintained locally and excluded from version control.

## Installation and Setup

### Prerequisites

- Python 3.11 or newer
- pip package manager
- Git
- Google AI Studio API key
- Internet connection

### 1. Clone the Repository

    git clone https://github.com/sanskarcoder29/TicketPilot.git

    cd TicketPilot

### 2. Create a Virtual Environment

    python -m venv .venv

### 3. Activate the Environment

For Windows Command Prompt:

    call .venv\Scripts\activate.bat

### 4. Install Dependencies

    python -m pip install -r requirements.txt

### 5. Configure the Gemini API Key

Create a local .env file from the provided template.

For Windows Command Prompt:

    copy .env.example .env

Open the .env file and configure:

    GEMINI_API_KEY=your_gemini_api_key_here

Generate an API key through Google AI Studio:

https://aistudio.google.com/apikey

Never commit or publicly share your actual API key.

### 6. Run the Application

    python main.py

Enter an order-related question when prompted.

Example:

    What's the status of order A123?

TicketPilot will request the relevant Python function, retrieve the order information, and generate a customer-friendly response.

## Testing

TicketPilot includes local validation and API-based function-calling tests.

### 1. Run Local Self-Tests

    python main.py --self-test

The local test suite validates six scenarios:

- Successful lookup of order A123.
- Successful lookup of order B456.
- Case-insensitive order ID handling.
- Unknown order detection using Z999.
- Empty order ID validation.
- Whitespace handling.

These tests run locally and do not make Gemini API requests.

### 2. Test Structured Function Calling

    python tool_call_test.py

This standalone test sends a request to Gemini and verifies that the model can generate a structured function call with the expected function name and arguments.

It makes one Gemini API request and does not execute the order lookup function.

### 3. Test the Complete Integration

    python main.py

Test using the following customer queries.

Known order:

    What's the status of order A123?

Expected behaviour:

The application retrieves the actual order record and generates a response containing its shipping status, tracking information, and estimated delivery date.

Unknown order:

    Can you check the delivery status of order Z999?

Expected behaviour:

The application identifies that the order does not exist in the demonstration database and communicates this clearly without inventing order details.

A successful complete interaction normally involves two Gemini API requests: one for the function call and another for the final response.

## Security Considerations

- API credentials are loaded through environment variables.
- The actual .env file is excluded using .gitignore.
- The virtual environment is excluded from version control.
- API keys must never be committed to public repositories.
- Function execution is restricted to predefined application functions.
- Tool arguments are processed by application-controlled Python code.
- Customer-facing answers are grounded in retrieved function results.

## Current Scope and Limitations

The current implementation demonstrates a single-tool customer support workflow focused on order status retrieval.

The order database is simulated and stored in memory. It does not provide persistent storage or real-time shipping information.

The current version does not yet implement multi-agent orchestration, ticket classification, RAG, policy retrieval, or a web-based API interface.

These capabilities form potential areas for future development.

## Future Enhancements

- Multi-tool customer support workflows.
- AI-powered support ticket classification and prioritization.
- Retrieval-Augmented Generation for knowledge-based information retrieval.
- Policy-grounded customer response generation.
- FastAPI-based application interface.
- Evaluation metrics for response quality and tool execution accuracy.
- Guardrails and intelligent escalation mechanisms.
- Persistent database integration.
- Integration with external customer support and shipping services.

## Project Objective

TicketPilot explores the practical application of Large Language Models, structured function calling, and external information retrieval in developing reliable AI-powered customer support applications.

The long-term objective is to evolve the prototype into a more comprehensive support automation system capable of understanding customer requests, retrieving relevant information, and generating trustworthy responses.

---

TicketPilot – Making Customer Support Smarter with AI.