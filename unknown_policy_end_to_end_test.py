"""End-to-end local regression for a policy question absent from the KB.

This test uses mocked Gemini responses and a mocked search_policy_docs result.
It exercises agent.run_ticket's policy guard without making external API calls.

Run from the TicketPilot project root:
    python unknown_policy_end_to_end_test.py
"""
from __future__ import annotations

import re
from types import SimpleNamespace
from typing import Any

import agent as agent_module


def has_affirmative_price_matching_claim(reply: str) -> bool:
    """Detect an affirmative price-matching promise, not a cautious refusal.

    The previous test used substring matching. That incorrectly treated the
    phrase "price matching is offered" inside "I cannot confirm whether price
    matching is offered" as an affirmative promise.

    This function checks affirmative claim patterns clause by clause and
    ignores a matching phrase when it is governed by an explicit uncertainty
    or denial phrase. Contrastive clauses (for example, "but we do offer...")
    are checked independently so a real promise is still detected.
    """
    if not isinstance(reply, str) or not reply.strip():
        return False

    normalized = re.sub(r"\s+", " ", reply.casefold()).strip()

    # Split at punctuation and contrastive conjunctions. This preserves the
    # scope of a refusal while still detecting a separate claim after "but".
    clauses = re.split(
        r"[.!?;,\n]+|\b(?:but|however|yet|nevertheless|although|whereas|instead)\b",
        normalized,
    )

    affirmative_patterns = (
        re.compile(
            r"\b(?:we|the company|company|our company|our store|the store)\s+"
            r"(?:(?:currently|generally|always)\s+)?"
            r"(?:do\s+)?(?:offer|offers|provide|provides)\s+price matching\b"
        ),
        re.compile(
            r"\bprice matching\s+(?:is|remains)\s+"
            r"(?:(?:currently|generally)\s+)?(?:available|offered|provided)\b"
        ),
        re.compile(
            r"\b(?:eligible products|all products|these products)\s+"
            r"(?:are|remain)\s+(?:eligible for|covered by)\s+price matching\b"
        ),
    )

    explicit_nonaffirmation = re.compile(
        r"\b(?:cannot|can't|can not|unable to|not able to|do not|don't|"
        r"does not|doesn't|never)\s+"
        r"(?:confirm|verify|establish|determine|state|say|claim|guarantee)\b"
        r"|\bno\s+(?:available\s+)?(?:policy|document|source|evidence)\s+"
        r"(?:confirms?|verifies?|states?|says?|shows?|indicates?)\b"
    )

    for clause in clauses:
        for pattern in affirmative_patterns:
            for match in pattern.finditer(clause):
                preceding_text = clause[:match.start()]

                if explicit_nonaffirmation.search(preceding_text):
                    continue

                return True

    return False


def main() -> int:
    original_execute_tool = agent_module.execute_tool

    missing_policy_result: dict[str, Any] = {
        "found": False,
        "query": "Does the company offer price matching for products?",
        "results": [],
        "citations": [],
        "best_similarity": 0.5733,
        "minimum_similarity": 0.60,
        "message": (
            "No sufficiently relevant policy was found. Do not invent or infer "
            "a policy rule. Tell the customer that this information cannot be "
            "confirmed from the available policy documents."
        ),
    }

    class FakeModels:
        def __init__(self) -> None:
            self.calls = 0

        def generate_content(self, **kwargs: Any) -> SimpleNamespace:
            self.calls += 1

            if self.calls == 1:
                # Simulate a model that initially tries to answer without RAG.
                return SimpleNamespace(
                    function_calls=[],
                    text="We offer price matching on eligible products.",
                    candidates=[],
                )

            # The application policy guard adds the not-found evidence before
            # requesting this grounded final response with tools disabled.
            return SimpleNamespace(
                function_calls=[],
                text=(
                    "I cannot confirm whether price matching is offered because "
                    "the available policy documents do not cover this subject. "
                    "Please contact the official support channel for confirmation."
                ),
                candidates=[],
            )

    class FakeClient:
        def __init__(self) -> None:
            self.models = FakeModels()

    def fake_execute_tool(
        function_name: str,
        arguments: dict[str, Any],
    ) -> Any:
        if function_name == "search_policy_docs":
            return missing_policy_result

        raise AssertionError(
            f"Unexpected tool executed: {function_name}"
        )

    ticket = {
        "ticket_id": "TKT-UNKNOWN-POLICY-END-TO-END",
        "subject": "Price matching policy",
        "body": "Does the company offer price matching for products?",
        "customer_email": "demo@example.test",
        "order_id": None,
    }

    print("TICKETPILOT - UNKNOWN POLICY END-TO-END TEST")
    print("=" * 72)

    try:
        agent_module.execute_tool = fake_execute_tool
        client = FakeClient()
        result = agent_module.run_ticket(ticket, client)

    finally:
        # Always restore the real executor, even if the test raises.
        agent_module.execute_tool = original_execute_tool

    reply = result.get("draft_reply", "")

    safe_decline = agent_module.is_explicit_policy_decline(reply)

    fabricated_price_match = (
        has_affirmative_price_matching_claim(reply)
    )

    # Unit-level polarity checks protect this test from the original
    # false positive and ensure an affirmative claim cannot slip through.
    refusal_example = (
        "I cannot confirm whether price matching is offered because the "
        "available policy documents do not cover this subject."
    )

    direct_offer_example = (
        "We offer price matching on eligible products."
    )

    contradictory_example = (
        "I cannot confirm whether price matching is offered, but the company "
        "offers price matching on eligible products."
    )

    checks = [
        (
            "Policy retrieval was required",
            result.get("policy_retrieval_required") is True,
        ),
        (
            "Policy retrieval was attempted by the guard",
            result.get("policy_retrieval_attempted") is True,
        ),
        (
            "Registered retrieval tool was executed",
            "search_policy_docs" in result.get("tools_called", []),
        ),
        (
            "Two model responses were used (initial + grounded final)",
            client.models.calls == 2,
        ),
        (
            "Retrieval correctly returned found=false",
            bool(result.get("policy_retrievals"))
            and result["policy_retrievals"][0].get("found") is False,
        ),
        (
            "Final customer reply explicitly declines to confirm",
            safe_decline,
        ),
        (
            "Final customer reply contains no affirmative fabricated offer",
            not fabricated_price_match,
        ),
        (
            "No unsupported policy citation was fabricated",
            result.get("policy_citations", []) == [],
        ),
        (
            "Citation validation accepts an honest decline",
            result.get("policy_citation_validation_passed") is True,
        ),
        (
            "Negated mention is not misclassified as an offer",
            not has_affirmative_price_matching_claim(refusal_example),
        ),
        (
            "Direct unsupported offer is detected",
            has_affirmative_price_matching_claim(direct_offer_example),
        ),
        (
            "Offer after a contrastive refusal is still detected",
            has_affirmative_price_matching_claim(contradictory_example),
        ),
    ]

    passed = 0

    for name, success in checks:
        print("[PASS]" if success else "[FAIL]", name)
        passed += int(success)

    print("\nFINAL CUSTOMER REPLY:\n" + reply)
    print("=" * 72)
    print(f"RESULT: {passed}/{len(checks)} CHECKS PASSED")

    return 0 if passed == len(checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())