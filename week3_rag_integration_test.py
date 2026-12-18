"""Local tests for TicketPilot Week 3 RAG-agent integration.

These tests do not call Gemini or the embedding API.
Run from the TicketPilot project root:
    python week3_rag_integration_test.py
"""
from __future__ import annotations

from types import SimpleNamespace
import agent as agent_module
from agent import (
    ALLOWED_TOOL_NAMES,
    add_policy_sources_to_reply,
    build_policy_evidence_message,
    build_policy_search_query,
    build_tool,
    collect_policy_citations,
    extract_cited_policy_citations,
    strip_generated_policy_sources_footer,
    requires_policy_retrieval,
    summarize_policy_retrieval,
    parse_ticket_ids,
    guard_unverified_technical_reply,
    enforce_simulated_escalation_disclosure,
    is_explicit_policy_decline,
)
from tools import classify_ticket_category


def run_test(name, callback):
    try:
        callback()
    except Exception as error:
        print("[FAIL]", name, "-", type(error).__name__, str(error))
        return False
    print("[PASS]", name)
    return True



def test_comma_separated_ticket_ids_are_parsed_and_deduplicated():
    assert parse_ticket_ids("TKT-1003, TKT-1004, TKT-1003") == [
        "TKT-1003", "TKT-1004"
    ]


def test_empty_ticket_id_list_is_rejected():
    try:
        parse_ticket_ids(" , , ")
    except ValueError:
        return
    raise AssertionError("An empty ticket ID list should be rejected.")

def test_five_tools_registered():
    declarations = build_tool().function_declarations
    names = {item.name for item in declarations}
    expected = {
        "lookup_order_status",
        "classify_ticket_category",
        "check_refund_eligibility",
        "escalate_to_human",
        "search_policy_docs",
    }
    assert names == expected
    assert names == ALLOWED_TOOL_NAMES


def test_refund_ticket_requires_policy_search():
    ticket = {"subject": "Refund request", "body": "Can I return this item?"}
    assert requires_policy_retrieval(ticket) is True


def test_shipping_ticket_requires_policy_search():
    ticket = {"subject": "Delayed shipment", "body": "My delivery is late."}
    assert requires_policy_retrieval(ticket) is True


def test_price_matching_question_requires_policy_search():
    ticket = {"subject": "Price matching", "body": "Do you offer price matching?"}
    assert requires_policy_retrieval(ticket) is True


def test_routine_order_status_does_not_force_policy_search():
    ticket = {"subject": "Order status", "body": "Please check order A123."}
    assert requires_policy_retrieval(ticket) is False


def test_duplicate_payment_uses_billing_policy_retrieval():
    ticket = {
        "subject": "Charged twice for one purchase",
        "body": "I can see two charges for a single purchase.",
    }
    assert requires_policy_retrieval(ticket) is True


def test_failed_payment_with_deduction_uses_billing_policy_retrieval():
    ticket = {
        "subject": "Payment failed but money was deducted",
        "body": "My bank account shows a deduction after a failed checkout.",
    }
    assert requires_policy_retrieval(ticket) is True


def test_refund_intent_precedes_shipping_facts_in_category():
    text = (
        "Conflicting order and refund information. I need a refund. "
        "One message says it was shipped and another says it was never delivered."
    )
    assert classify_ticket_category(text) == "billing"


def test_application_crash_is_classified_as_bug():
    assert classify_ticket_category(
        "Application crashes during login and shows an error."
    ) == "bug"


def test_technical_guard_removes_unverified_incident_and_troubleshooting_claims():
    reply = (
        "Our team is aware of login instability issues. "
        "Please clear your device's cache or restart your device."
    )
    ticket = {"subject": "Application crashes during login"}
    guarded = guard_unverified_technical_reply(reply, ticket, "bug")
    assert "team is aware" not in guarded.lower()
    assert "clear your device" not in guarded.lower()
    assert "cannot confirm the cause" in guarded.lower()
    assert "app version" in guarded.lower()


def test_technical_guard_does_not_change_non_bug_replies():
    reply = "Our team is aware of the shipping delay."
    ticket = {"subject": "Delayed package"}
    assert guard_unverified_technical_reply(reply, ticket, "shipping") == reply


def test_explicit_policy_decline_is_detected():
    assert is_explicit_policy_decline(
        "This policy cannot be confirmed from the available documents."
    ) is True


def test_search_query_uses_ticket_context_and_is_bounded():
    ticket = {"subject": "Refund deadline", "body": "When must I request a refund?"}
    query = build_policy_search_query(ticket)
    assert "Refund deadline" in query
    assert "When must I request a refund?" in query
    assert len(query) <= 1200


def test_retrieval_record_preserves_source_chunk_and_text():
    result = {
        "found": True,
        "best_similarity": 0.73,
        "minimum_similarity": 0.60,
        "results": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
            "text": "Refund requests must be raised within 30 calendar days.",
        }],
        "citations": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
        }],
    }
    record = summarize_policy_retrieval("refund deadline", result)
    assert record["found"] is True
    assert record["citations"][0]["source"] == "refund_policy.txt"
    assert record["retrieved_chunks"][0]["text"].startswith("Refund requests")


def test_no_match_is_recorded_as_not_found():
    record = summarize_policy_retrieval(
        "price matching",
        {"found": False, "results": [], "best_similarity": 0.57},
    )
    assert record["found"] is False
    assert record["citations"] == []
    assert record["retrieved_chunks"] == []


def test_evidence_message_contains_actual_retrieved_text():
    record = summarize_policy_retrieval(
        "refund deadline",
        {
            "found": True,
            "results": [{
                "source": "refund_policy.txt",
                "chunk_id": "refund_policy.txt#chunk-001",
                "similarity": 0.73,
                "text": "Refund requests must be raised within 30 calendar days.",
            }],
        },
    )
    message = build_policy_evidence_message({"ticket_id": "TKT-TEST"}, record)
    assert "refund_policy.txt" in message
    assert "refund_policy.txt#chunk-001" in message
    assert "30 calendar days" in message


def test_unknown_policy_instruction_is_explicit():
    record = summarize_policy_retrieval(
        "price matching",
        {"found": False, "results": [], "message": "No match."},
    )
    message = build_policy_evidence_message({"ticket_id": "TKT-UNKNOWN"}, record)
    assert "cannot be confirmed" in message
    assert "Do not invent" in message


def test_policy_citations_are_deduplicated():
    retrievals = [
        {"found": True, "citations": [{"source": "refund_policy.txt", "chunk_id": "refund_policy.txt#chunk-001", "similarity": 0.73}]},
        {"found": True, "citations": [{"source": "refund_policy.txt", "chunk_id": "refund_policy.txt#chunk-001", "similarity": 0.72}]},
    ]
    citations = collect_policy_citations(retrievals)
    assert len(citations) == 1


def test_final_reply_gets_exact_source_reference():
    citations = [{
        "source": "refund_policy.txt",
        "chunk_id": "refund_policy.txt#chunk-001",
        "similarity": 0.73,
    }]
    reply = add_policy_sources_to_reply("Refund requests have a 30-day window.", citations)
    assert "refund_policy.txt" in reply
    assert "refund_policy.txt#chunk-001" in reply




def test_generated_footer_does_not_count_all_retrieved_chunks_as_used():
    reply = (
        "The shipment is delayed. Estimated dates are not guaranteed "
        "(shipping_policy.txt#chunk-001).\n\n"
        "Policy sources used:\n"
        "- shipping_policy.txt (shipping_policy.txt#chunk-001)\n"
        "- refund_policy.txt (refund_policy.txt#chunk-001)\n"
        "- escalation_policy.txt (escalation_policy.txt#chunk-001)"
    )
    cleaned = strip_generated_policy_sources_footer(reply)
    assert "refund_policy.txt" not in cleaned
    assert "escalation_policy.txt" not in cleaned
    assert "shipping_policy.txt#chunk-001" in cleaned


def test_only_inline_cited_chunks_are_marked_as_used():
    retrievals = [{
        "found": True,
        "citations": [
            {"source": "shipping_policy.txt", "chunk_id": "shipping_policy.txt#chunk-001", "similarity": 0.73},
            {"source": "refund_policy.txt", "chunk_id": "refund_policy.txt#chunk-001", "similarity": 0.61},
            {"source": "escalation_policy.txt", "chunk_id": "escalation_policy.txt#chunk-001", "similarity": 0.60},
        ],
    }]
    reply = (
        "Estimated delivery dates are not guaranteed "
        "(shipping_policy.txt#chunk-001).\n\n"
        "Policy sources used:\n"
        "- shipping_policy.txt (shipping_policy.txt#chunk-001)\n"
        "- refund_policy.txt (refund_policy.txt#chunk-001)\n"
        "- escalation_policy.txt (escalation_policy.txt#chunk-001)"
    )
    cited = extract_cited_policy_citations(reply, retrievals)
    assert len(cited) == 1
    assert cited[0]["source"] == "shipping_policy.txt"


def test_reply_footer_is_rebuilt_using_only_cited_chunks():
    reply = (
        "The shipment is delayed (shipping_policy.txt#chunk-001).\n\n"
        "Policy sources used:\n"
        "- shipping_policy.txt (shipping_policy.txt#chunk-001)\n"
        "- refund_policy.txt (refund_policy.txt#chunk-001)"
    )
    cited = [{
        "source": "shipping_policy.txt",
        "chunk_id": "shipping_policy.txt#chunk-001",
        "similarity": 0.73,
    }]
    corrected = add_policy_sources_to_reply(reply, cited)
    assert "shipping_policy.txt#chunk-001" in corrected
    assert "refund_policy.txt" not in corrected
    assert corrected.count("Policy citations used:") == 1


def test_unreferenced_retrieved_chunks_are_not_reported_as_used():
    retrievals = [{
        "found": True,
        "citations": [
            {"source": "shipping_policy.txt", "chunk_id": "shipping_policy.txt#chunk-001", "similarity": 0.73},
            {"source": "refund_policy.txt", "chunk_id": "refund_policy.txt#chunk-001", "similarity": 0.61},
        ],
    }]
    reply = "Estimated delivery dates are not guaranteed (shipping_policy.txt#chunk-001)."
    retrieved = collect_policy_citations(retrievals)
    cited = extract_cited_policy_citations(reply, retrievals)
    assert len(retrieved) == 2
    assert len(cited) == 1
    assert cited[0]["source"] == "shipping_policy.txt"


def test_missing_inline_citation_is_flagged_not_fabricated():
    """A retrieved source must not silently be reported as used if omitted."""
    original_execute_tool = agent_module.execute_tool
    fake_policy_result = {
        "found": True,
        "best_similarity": 0.73,
        "minimum_similarity": 0.60,
        "results": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
            "text": "Refund requests must be raised within 30 calendar days.",
        }],
        "citations": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
        }],
    }

    class FakeModels:
        def __init__(self):
            self.calls = 0
        def generate_content(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(function_calls=[], text="Unverified draft.", candidates=[])
            return SimpleNamespace(
                function_calls=[],
                text="The refund request period is 30 calendar days.",
                candidates=[],
            )

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    def fake_execute_tool(function_name, arguments):
        if function_name == "search_policy_docs":
            return fake_policy_result
        raise AssertionError(f"Unexpected tool: {function_name}")

    ticket = {
        "ticket_id": "TKT-RAG-MISSING-CITATION",
        "subject": "Refund request deadline",
        "body": "When must I request a refund?",
        "customer_email": "demo@example.test",
        "order_id": "B456",
    }

    try:
        agent_module.execute_tool = fake_execute_tool
        result = agent_module.run_ticket(ticket, FakeClient())
    finally:
        agent_module.execute_tool = original_execute_tool

    assert result["retrieved_policy_citations"]
    assert result["policy_citations"] == []
    assert result["uncited_retrieved_policy_citations"]
    assert result["policy_citation_validation_passed"] is False
    assert "Policy citations used:" not in result["draft_reply"]

def test_policy_guard_retrieves_before_finalizing():
    """A policy-related ticket must retrieve evidence even if Gemini omits the tool."""
    original_execute_tool = agent_module.execute_tool

    fake_policy_result = {
        "found": True,
        "best_similarity": 0.73,
        "minimum_similarity": 0.60,
        "results": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
            "text": "Refund requests for delivered products must be raised within 30 calendar days.",
        }],
        "citations": [{
            "source": "refund_policy.txt",
            "chunk_id": "refund_policy.txt#chunk-001",
            "similarity": 0.73,
        }],
        "message": "Use only retrieved policy text.",
    }

    class FakeModels:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return SimpleNamespace(
                    function_calls=[],
                    text="This preliminary draft must not be used before policy retrieval.",
                    candidates=[],
                )
            return SimpleNamespace(
                function_calls=[],
                text=(
                    "The demonstration policy allows a delivered-product "
                    "refund request within 30 calendar days "
                    "(refund_policy.txt#chunk-001)."
                ),
                candidates=[],
            )

    class FakeClient:
        def __init__(self):
            self.models = FakeModels()

    def fake_execute_tool(function_name, arguments):
        if function_name == "search_policy_docs":
            return fake_policy_result
        raise AssertionError(f"Unexpected tool in this test: {function_name}")

    ticket = {
        "ticket_id": "TKT-RAG-GUARD-TEST",
        "subject": "Refund request deadline",
        "body": "Can I request a refund for my delivered product?",
        "customer_email": "demo@example.test",
        "order_id": "B456",
    }

    try:
        agent_module.execute_tool = fake_execute_tool
        fake_client = FakeClient()
        result = agent_module.run_ticket(ticket, fake_client)
    finally:
        agent_module.execute_tool = original_execute_tool

    assert fake_client.models.calls == 2
    assert result["policy_retrieval_required"] is True
    assert result["policy_retrieval_attempted"] is True
    assert "search_policy_docs" in result["tools_called"]
    assert result["policy_citations"][0]["source"] == "refund_policy.txt"
    assert len(result["retrieved_policy_citations"]) == 1
    assert result["uncited_retrieved_policy_citations"] == []
    assert result["policy_citation_validation_passed"] is True
    assert "refund_policy.txt#chunk-001" in result["draft_reply"]



def test_simulated_escalation_rewrites_routed_request_claim():
    reply = (
        "Payment disputes require human review. "
        "I have routed your request for further assistance."
    )
    corrected = enforce_simulated_escalation_disclosure(
        reply,
        [{"ticket_id": "TKT-TEST", "simulated": True}],
    )
    assert "I have routed your request" not in corrected
    assert "Transparency note:" in corrected
    assert "does not contact, notify, or assign a real employee" in corrected
    assert "official support channel" in corrected
    assert corrected.lower().count("transparency note:") == 1


def test_simulated_escalation_rewrites_third_person_routing_claim():
    reply = (
        "We have routed your request for human review so that our team "
        "can assist you further."
    )
    corrected = enforce_simulated_escalation_disclosure(
        reply,
        [{"ticket_id": "TKT-TEST", "simulated": True}],
    )
    assert "we have routed" not in corrected.lower()
    assert "our team can assist you further" not in corrected.lower()
    assert "Transparency note:" in corrected
    assert corrected.lower().count("transparency note:") == 1


def test_simulated_escalation_guard_leaves_non_escalated_reply_unchanged():
    reply = "Please contact the official billing support channel directly."
    assert enforce_simulated_escalation_disclosure(reply, []) == reply


def test_simulated_escalation_disclosure_is_not_duplicated():
    reply = (
        "Hello Ethan,\n\n"
        "I have routed your request for further assistance.\n\n"
        "Please note that a simulated local review record has been created "
        "for your request; this is part of our learning project and does "
        "not notify or contact a real human agent.\n\n"
        "Transparency note: TicketPilot only stores simulated human-review "
        "records locally. No real employee has been contacted or notified."
    )
    corrected = enforce_simulated_escalation_disclosure(
        reply,
        [{"ticket_id": "TKT-TEST", "simulated": True}],
    )
    assert corrected.lower().count("transparency note:") == 1
    assert corrected.lower().count("simulated local review") == 0
    assert "I have routed your request" not in corrected
    assert "official support channel" in corrected

def main():
    tests = [
        ("Comma-separated ticket IDs are parsed and deduplicated", test_comma_separated_ticket_ids_are_parsed_and_deduplicated),
        ("Empty ticket ID lists are rejected", test_empty_ticket_id_list_is_rejected),
        ("Exactly five tools are registered", test_five_tools_registered),
        ("Refund-related tickets require policy retrieval", test_refund_ticket_requires_policy_search),
        ("Shipping-related tickets require policy retrieval", test_shipping_ticket_requires_policy_search),
        ("Price-matching questions require policy retrieval", test_price_matching_question_requires_policy_search),
        ("Routine order-status questions do not force policy retrieval", test_routine_order_status_does_not_force_policy_search),
        ("Duplicate-payment complaints require billing-policy retrieval", test_duplicate_payment_uses_billing_policy_retrieval),
        ("Failed payments with deductions require billing-policy retrieval", test_failed_payment_with_deduction_uses_billing_policy_retrieval),
        ("Refund intent takes precedence over shipping facts", test_refund_intent_precedes_shipping_facts_in_category),
        ("Application crashes are classified as bugs", test_application_crash_is_classified_as_bug),
        ("Technical guard removes unsupported incident and troubleshooting claims", test_technical_guard_removes_unverified_incident_and_troubleshooting_claims),
        ("Technical guard leaves non-bug replies unchanged", test_technical_guard_does_not_change_non_bug_replies),
        ("Simulated escalation rewrites first-person routing claims", test_simulated_escalation_rewrites_routed_request_claim),
        ("Simulated escalation rewrites team-routing claims", test_simulated_escalation_rewrites_third_person_routing_claim),
        ("Non-escalated replies remain unchanged", test_simulated_escalation_guard_leaves_non_escalated_reply_unchanged),
        ("Simulated escalation disclosure is not duplicated", test_simulated_escalation_disclosure_is_not_duplicated),
        ("Explicit policy declines are detected", test_explicit_policy_decline_is_detected),
        ("Search query uses ticket context and is bounded", test_search_query_uses_ticket_context_and_is_bounded),
        ("Retrieved record preserves source, chunk and text", test_retrieval_record_preserves_source_chunk_and_text),
        ("Unknown policy is recorded as not found", test_no_match_is_recorded_as_not_found),
        ("Evidence message includes retrieved policy text", test_evidence_message_contains_actual_retrieved_text),
        ("Unknown-policy instruction forbids invention", test_unknown_policy_instruction_is_explicit),
        ("Policy citations are deduplicated", test_policy_citations_are_deduplicated),
        ("Final reply receives exact source reference", test_final_reply_gets_exact_source_reference),
        ("Generated footer is excluded from citation auditing", test_generated_footer_does_not_count_all_retrieved_chunks_as_used),
        ("Only inline-cited chunks are marked as used", test_only_inline_cited_chunks_are_marked_as_used),
        ("Reply footer is rebuilt using only cited chunks", test_reply_footer_is_rebuilt_using_only_cited_chunks),
        ("Unreferenced retrieved chunks are not reported as used", test_unreferenced_retrieved_chunks_are_not_reported_as_used),
        ("Missing inline citations are flagged rather than fabricated", test_missing_inline_citation_is_flagged_not_fabricated),
        ("Policy guard retrieves before finalizing an unsupported draft", test_policy_guard_retrieves_before_finalizing),
    ]

    print("TICKETPILOT - WEEK 3 RAG INTEGRATION TESTS")
    print("=" * 72)
    passed = sum(run_test(name, fn) for name, fn in tests)
    print("=" * 72)
    print(f"RESULT: {passed}/{len(tests)} TESTS PASSED")
    return 0 if passed == len(tests) else 1


if __name__ == "__main__":
    raise SystemExit(main())
