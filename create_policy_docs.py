"""Create TicketPilot's fictional policy knowledge base.

These documents are synthetic examples for the TicketPilot learning project.
They are not real SkillMe or real-company policies.
"""

from pathlib import Path

POLICY_DIR = Path(__file__).resolve().parent / "policy_docs"

POLICY_DOCUMENTS = {
    "refund_policy.txt": """
TICKETPILOT DEMONSTRATION COMPANY
REFUND REVIEW POLICY
Document ID: POLICY-REFUND-001
Policy version: 1.0

IMPORTANT: This is a fictional policy created for the TicketPilot
learning project. It is not an actual company policy.

1. Refund requests for delivered products must be raised within
30 calendar days from the recorded delivery date.

2. Products submitted for refund review should be unused,
in their original condition, and include the standard accessories
and packaging supplied with the order.

3. A delivered order may be submitted for refund review.
A cancelled order may also be submitted for review, but the
payment-capture status must be checked before any refund decision.

4. Refund eligibility returned by TicketPilot is preliminary
review eligibility only. It does not mean a refund is approved,
issued, or processed.

5. The customer must provide a valid order ID. If the order ID
is missing or cannot be found, request clarification instead
of guessing.

6. The final refund decision requires human review.
Do not promise that a refund will be approved.

7. This policy does not specify a refund-processing timeline.
Never invent or promise a number of working days.
""",

    "shipping_policy.txt": """
TICKETPILOT DEMONSTRATION COMPANY
SHIPPING AND DELIVERY POLICY
Document ID: POLICY-SHIPPING-001
Policy version: 1.0

IMPORTANT: This is a fictional policy created for the TicketPilot
learning project. It is not an actual company policy.

1. Estimated delivery dates shown in order information are
estimates, not guaranteed delivery commitments.

2. Customers may use the tracking information associated
with their order to check the latest available shipment status.

3. Tracking information may not update continuously.
A temporary lack of tracking updates does not independently
prove that a parcel is lost.

4. If an order is marked delayed or its estimated delivery date
has passed, the support agent should acknowledge the delay
and review the available order information.

5. If an order remains undelivered more than two business days
after its estimated delivery date, the case should be referred
for human review.

6. Never invent a new delivery date, claim that a courier has
been contacted, or promise that a parcel will arrive on a
particular day unless verified information is available.

7. If the order record does not contain an estimated delivery
date, explain that the available system cannot confirm one.

8. A package or product reported as damaged during shipping,
transit, or delivery must initially be handled as a shipping
and delivery issue. Ask the customer for the order ID and a
clear description of the damage. If the support channel permits,
the customer may provide photographs of the outer package and
the damaged item. This demonstration policy does not define a
replacement, refund, compensation, collection, or pickup process
for damaged deliveries. Do not promise any of these outcomes;
explain that the available shipping policy cannot confirm them.
""",

    "returns_policy.txt": """
TICKETPILOT DEMONSTRATION COMPANY
PRODUCT RETURNS POLICY
Document ID: POLICY-RETURNS-001
Policy version: 1.0

IMPORTANT: This is a fictional policy created for the TicketPilot
learning project. It is not an actual company policy.

1. A customer should initiate a product return request within
30 calendar days from the recorded delivery date.

2. Products submitted for return should be unused and in
their original condition.

3. The customer should include the standard accessories
and packaging supplied with the product.

4. A return request must include a valid order ID so that
the support team can identify the relevant purchase.

5. A return request and a refund request are related but
are not identical. Do not claim that submitting a return
request automatically guarantees a refund.

6. TicketPilot can retrieve order information and provide
preliminary refund-review eligibility. It cannot approve,
collect, or process an actual returned product.

7. If the return conditions are unclear or the product
condition cannot be verified, request human review.

8. This demonstration policy does not define a return
shipping label, pickup arrangement, or processing deadline.
Do not invent these details.
""",

    "billing_policy.txt": """
TICKETPILOT DEMONSTRATION COMPANY
BILLING AND PAYMENT SUPPORT POLICY
Document ID: POLICY-BILLING-001
Policy version: 1.0

IMPORTANT: This is a fictional policy created for the TicketPilot
learning project. It is not an actual company policy.

1. A customer reporting a duplicate charge, unauthorized
transaction, or payment dispute must be handled as a billing
issue.

2. TicketPilot's demonstration order database does not contain
bank statements, payment gateway records, or transaction-level
payment history.

3. The order lookup and merchandise refund eligibility tools
cannot verify whether a payment was duplicated or whether
a bank transaction succeeded.

4. Never use merchandise refund eligibility as evidence that
a duplicate payment occurred or that a payment has been reversed.

5. Ask the customer to contact the appropriate secure billing
support channel and provide the transaction reference, date,
and amount through that secure channel.

6. Do not ask customers to disclose passwords, card security
codes, one-time passwords, or complete payment-card numbers.

7. Duplicate-payment and unresolved payment disputes require
human review.

8. This policy does not define a payment investigation timeline.
Never promise that a disputed amount will be reversed by
a specific date.
""",

    "escalation_policy.txt": """
TICKETPILOT DEMONSTRATION COMPANY
HUMAN REVIEW AND ESCALATION POLICY
Document ID: POLICY-ESCALATION-001
Policy version: 1.0

IMPORTANT: This is a fictional policy created for the TicketPilot
learning project. It is not an actual company policy.

1. A ticket should be referred for human review when the
available system information is insufficient to provide
a reliable answer.

2. Duplicate-payment complaints and unauthorized payment
concerns require human review because TicketPilot cannot
inspect payment transactions.

3. Conflicting order identifiers, contradictory order records,
or unresolved important facts should be referred for review.

4. Shipping cases that remain undelivered more than two
business days after the estimated delivery date should
be referred for human review.

5. When a customer asks about a policy that is not covered
by the available policy documents, the agent must state
that the policy cannot be confirmed and should request
human assistance where necessary.

6. Escalation notes should contain a concise reason and
the relevant ticket identifier. Do not include passwords,
payment-card security codes, or unnecessary personal data.

7. TicketPilot's escalation function only creates a simulated
local human-review record. It does not notify, contact,
or assign a real employee.

8. The customer-facing reply must never claim that a real
human has been contacted or that an external support case
has been opened.
""",
}


def main() -> None:
    """Write all five policy files to policy_docs/."""
    POLICY_DIR.mkdir(parents=True, exist_ok=True)

    for filename, content in POLICY_DOCUMENTS.items():
        file_path = POLICY_DIR / filename
        file_path.write_text(content.strip() + "\n", encoding="utf-8")
        print(f"[CREATED] {filename}")

    print("\nPolicy knowledge base created successfully.")
    print("Total policy documents:", len(POLICY_DOCUMENTS))
    print("Location:", POLICY_DIR)


if __name__ == "__main__":
    main()
