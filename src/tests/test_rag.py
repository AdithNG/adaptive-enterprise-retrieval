import json
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adaptive_retrieval.embedding import LocalEmbedder, QUERY_INSTRUCTION
from adaptive_retrieval.generation import (
    GenerationOutput, PreparedPrompt, check_answer, check_citation_retry, citation_markers,
    citation_retry_request, prepare_prompt, quote_match,
)
from adaptive_retrieval.models import Chunk
from adaptive_retrieval.pipeline import RagPipeline
from adaptive_retrieval.rag_cli import format_result


CHUNK = Chunk(
    "doc::chunk-0", "doc",
    "Create a replacement key, update clients, then revoke the old key.",
    "wiki", "wiki/keys.txt", 0, 65,
)


def output(record, finish="stop"):
    return GenerationOutput(
        json.dumps(record), 160, 45, 20.0, 4.0, 30.0, finish,
    )


def valid_record():
    return {
        "status": "answer",
        "answer": "Create a replacement key, update clients, then revoke the old key. [S1]",
        "citations": [{"source": "S1", "quote": CHUNK.text}],
    }


class CitationTests(unittest.TestCase):
    def test_valid_quote_preserves_source_address(self):
        checked = check_answer(output(valid_record()), {"S1": CHUNK})
        self.assertEqual(checked.status, "answer")
        self.assertEqual(checked.citations[0]["chunk_id"], CHUNK.id)
        self.assertEqual(checked.citations[0]["path"], CHUNK.path)

    def test_fail_closed_for_bad_or_incomplete_evidence(self):
        cases = [
            ({"status": "insufficient_evidence"}, "model_reported_insufficient_evidence"),
            ({**valid_record(), "citations": []}, "missing_or_excess_citations"),
            ({**valid_record(), "citations": [{"source": "S99", "quote": CHUNK.text}]}, "unknown_citation"),
            ({**valid_record(), "citations": [{"source": "S1", "quote": "Revoke the old key before anything else."}]}, "quote_not_in_source"),
            ({**valid_record(), "answer": "First revoke the old key [S9]."}, "citation_markers_do_not_match"),
            (["invalid structure"], "invalid_response_format"),
            ({**valid_record(), "answer": ""}, "empty_answer"),
        ]
        for record, reason in cases:
            with self.subTest(reason=reason):
                checked = check_answer(output(record), {"S1": CHUNK})
                self.assertEqual(checked.status, "refusal")
                self.assertEqual(checked.reason, reason)
        self.assertEqual(
            check_answer(output(valid_record(), "length"), {"S1": CHUNK}).reason,
            "incomplete_generation",
        )

    def test_whitespace_normalization_does_not_allow_changed_words(self):
        record = valid_record()
        record["citations"][0]["quote"] = CHUNK.text.replace(", ", ",\n")
        self.assertEqual(check_answer(output(record), {"S1": CHUNK}).status, "answer")
        record["citations"][0]["quote"] = "Create a replacement key and immediately revoke the old key."
        self.assertEqual(check_answer(output(record), {"S1": CHUNK}).status, "refusal")


LIST_CHUNK = Chunk(
    "runbook::chunk-0", "runbook",
    "Mitigation:\n- Use an idempotency key to avoid double processing.\n"
    "- Retry with **exponential backoff** and jitter.\n"
    "> The `api_key` header is required for every retry.",
    "wiki", "wiki/runbook.md", 0, 160,
)


class TolerantQuoteTests(unittest.TestCase):
    def test_formatting_the_model_drops_still_matches(self):
        cases = {
            "Use an idempotency key to avoid double processing.": "exact",
            "use an idempotency key to avoid double processing": "formatting",
            "Retry with exponential backoff and jitter.": "formatting",
            "The api_key header is required for every retry.": "formatting",
            "\u201cRetry with exponential backoff and jitter.\u201d": "formatting",
            "...Use an idempotency key to avoid double processing...": "formatting",
        }
        for quote, kind in cases.items():
            with self.subTest(quote=quote):
                self.assertEqual(quote_match(quote, LIST_CHUNK.text), kind)

    def test_changed_reordered_or_tiny_segments_do_not_match(self):
        for quote in [
            "Use an idempotency key to avoid triple processing.",
            "Retry with exponential backoff... use an idempotency key",
            "Use an... retry with exponential backoff",
            "Use an idempotency key... retry with exponential backoff",
            "Retry with exponential backoff - jitter",
            "Retry with exponential backoff and jitter. Always.",
        ]:
            with self.subTest(quote=quote):
                self.assertIsNone(quote_match(quote, LIST_CHUNK.text))

    def test_cropping_or_formatting_cannot_change_the_meaning(self):
        cases = [
            ("5 business days for delivery", "We need 15 business days for delivery."),
            ("5 business days for delivery", "We need 1.5 business days for delivery."),
            ("096 bytes is the header limit", "4,096 bytes is the header limit"),
            ("30 minutes is the typical time", "15-30 minutes is the typical time"),
            ("30 minutes is the typical time", "15 to 30 minutes is the typical time"),
            ("30 minutes is the typical time", "15 - 30 minutes is the typical time"),
            ("the typical wait in minutes is 15", "the typical wait in minutes is 15 to 30"),
            ("latency target is 15", "latency target is 150 ms"),
            ("latency target is 15", "latency target is 15 %"),
            ("the budget ceiling is 5", "the budget ceiling is 5 million"),
            ("5% margin change expected", "-5% margin change expected"),
            ("available in us-east region", "The API is unavailable in us-east region."),
            ("available in us-east region", "The API is not available in us-east region."),
            ("available in us-east region", "The API isn't currently available in us-east region."),
            ("production traffic is allowed", "non-production traffic is allowed"),
            ("The service is ... available in us-east", "The service is not currently available in us-east."),
            ("Acme response time ... is 4 hours", "Acme response time is 9 hours. Globex is 4 hours."),
            ("the limit is 23 requests", "the limit is 2*3 requests"),
            ("the capacity is 102 units", "the capacity is 10" + chr(0xB2) + " units"),
            ("set maxtokens to the limit", "set max_tokens to the limit"),
            ("500 ms triggers a page", "Rule:" + chr(10) + "> 500 ms triggers a page"),
            ("2000ms for 10 minutes", "P95 latency > 2000ms for 10 minutes."),
            ("2000ms for 10 minutes", "P95 latency >2000ms for 10 minutes."),
            ("link speed is 10 MB per second", "link speed is 10 Mb per second"),
            ("ask us for the report", "ask US for the report"),
            ("5) Emit detailed telemetry", "3) Emit detailed telemetry"),
            ("045) to ensure the proxy restarts", "(p = 0.045) to ensure the proxy restarts"),
            # A wrapped prose line keeps its negation; a cell's own "No" still counts.
            ("require approval for rotation", "Admins do not" + chr(10) + "require approval for rotation"),
            ("require approval for rotation", "Admins do not\\nrequire approval for rotation"),
            ("\\nrequire approval for rotation", "Admins do not" + chr(10) + "require approval for rotation"),
            ("2 hours\\nSev2: 1 day", "Sev1: 12 hours" + chr(10) + "Sev2: 1 day"),
            # Dropping a rule cannot splice the text on either side into one token.
            ("Sev0: 30 minutesSev1", "Sev0: 30 minutes\n-----\nSev1: 2 hours"),
            ("Strongly recommend external storage", "| Optional | No Strongly recommend external storage |"),
            ("uploaded to incident ticket", "uploaded to incident ticketing"),
            ("us for the quarterly report", "US for the quarterly report"),
        ]
        for quote, source in cases:
            with self.subTest(quote=quote, source=source):
                self.assertIsNone(quote_match(quote, source))

    def test_legitimate_crops_still_match(self):
        for quote, source in [
            ("eviction_rate > 0.5% for pages", "thresholds (eviction_rate > 0.5% for pages), then page"),
            ("30 seconds is the new timeout", "It moved to 30 seconds is the new timeout"),
            ("available in us-east region", "No downtime, available in us-east region."),
            ("Emit detailed telemetry", "3) Emit **detailed** telemetry"),
            ("3) Emit detailed telemetry", "3) Emit **detailed** telemetry"),
            ("5 replicas per region", "Plan:" + chr(10) + "- 5 replicas per region"),
            ("5 business days for delivery", "15 business days for delivery or 5 business days for delivery."),
            # A negation does not cross a table cell, paragraph break or new list item.
            ("Strongly recommend external storage", "| Optional | No | Strongly recommend external storage |"),
            ("Rotate keys every 90 days", "Breaking changes: no" + chr(10) * 2 + "Rotate keys every 90 days"),
            ("Rotate keys every 90 days", "Breaking changes: no" + chr(10) + "- Rotate keys every 90 days"),
            # Escaped line breaks separate tokens; a decoded bullet is still markup.
            ("uploaded to incident ticket.", "uploaded to incident ticket.\\n\\nPost-incident review"),
            ("Success criteria: containment within 45 minutes", "error-rate.\\n- Success criteria: containment within 45 minutes"),
            # A model may escape the source's real line breaks inside its JSON quote.
            ("Sev0: 30 minutes\\nSev1: 2 hours", "TTM" + chr(10) + "Sev0: 30 minutes" + chr(10) + "Sev1: 2 hours"),
            ("- short: <128\\n- medium: 128-1024", "Buckets:" + chr(10) + "- short: <128" + chr(10) + "- medium: 128-1024"),
            # Heading underlines and rules are formatting, kept or dropped.
            ("TTM (same across tiers)\nSev0: 30 minutes", "TTM (same across tiers)\n-----------\nSev0: 30 minutes"),
            ("TTM targets\n=====\nSev0: 30 minutes", "TTM targets\n===========\nSev0: 30 minutes"),
            # The underline keeps the heading a boundary, so its "not" stays there.
            ("Rotate keys every 90 days", "Not supported\n-------------\nRotate keys every 90 days"),
            # A two-letter first word may change its capital.
            ("in the rare case of conflict", "In the rare case of conflict"),
        ]:
            with self.subTest(quote=quote):
                self.assertIsNotNone(quote_match(quote, source))

    def test_cropped_digit_cannot_become_a_verified_answer(self):
        chunk = Chunk("c", "d", "We need 15 business days for delivery.", "w", None, 0, 38)
        record = {"status": "answer", "answer": "5 business days. [S1]",
                  "citations": [{"source": "S1", "quote": "5 business days for delivery"}]}
        self.assertEqual(check_answer(output(record), {"S1": chunk}).reason, "quote_not_in_source")

    def test_grouped_markers_are_parsed_and_other_brackets_ignored(self):
        self.assertEqual(
            citation_markers("Retry [S1, S2] and log [S3][S4] before [DONE] or [S5 and 6]."),
            {"S1", "S2", "S3", "S4"},
        )

    def test_markers_must_be_quoted_sources_but_quotes_need_not_be_marked(self):
        sources = {"S1": CHUNK, "S2": LIST_CHUNK}
        record = {
            "status": "answer",
            "answer": "Rotate the key, then retry with backoff. [S1, S2]",
            "citations": [
                {"source": "S1", "quote": CHUNK.text},
                {"source": "S2", "quote": "- Retry with exponential backoff and jitter."},
            ],
        }
        checked = check_answer(output(record), sources)
        self.assertEqual(checked.status, "answer")
        self.assertEqual([c["quote_match"] for c in checked.citations], ["exact", "formatting"])
        record["answer"] = "Rotate the key. [S1]"
        self.assertEqual(check_answer(output(record), sources).status, "answer")
        record["answer"] = "Rotate the key. [S1][S2][S3]"
        self.assertEqual(check_answer(output(record), sources).reason, "citation_markers_do_not_match")
        record["answer"] = "Rotate the key."
        self.assertEqual(check_answer(output(record), sources).reason, "citation_markers_do_not_match")

    def test_a_quote_under_the_wrong_label_is_credited_to_its_source(self):
        record = {
            "status": "answer",
            "answer": "Retry with backoff. [S1]",
            "citations": [{"source": "S1", "quote": "Retry with exponential backoff and jitter."}],
        }
        checked = check_answer(output(record), {"S1": CHUNK, "S2": LIST_CHUNK})
        self.assertEqual(checked.status, "answer")
        self.assertEqual(checked.answer, "Retry with backoff. [S2]")
        citation = checked.citations[0]
        self.assertEqual((citation["source"], citation["cited_as"], citation["repair"], citation["chunk_id"]),
                         ("S2", "S1", "relabeled", LIST_CHUNK.id))

    def test_a_marker_stays_when_its_label_keeps_a_verified_quote(self):
        record = {
            "status": "answer",
            "answer": "Rotate, then retry with backoff. [S1]",
            "citations": [{"source": "S1", "quote": CHUNK.text},
                          {"source": "S1", "quote": "Retry with exponential backoff and jitter."}],
        }
        checked = check_answer(output(record), {"S1": CHUNK, "S2": LIST_CHUNK})
        self.assertEqual(checked.answer, record["answer"])
        self.assertEqual([c["source"] for c in checked.citations], ["S1", "S2"])
        self.assertEqual([c["repair"] for c in checked.citations], [None, "relabeled"])

    def test_moved_markers_are_rewritten_inside_groups(self):
        record = {
            "status": "answer",
            "answer": "Retry with backoff [S1, S2] and send the key [S3].",
            "citations": [{"source": "S1", "quote": "Retry with exponential backoff and jitter."},
                          {"source": "S2", "quote": "Use an idempotency key to avoid double processing."},
                          {"source": "S3", "quote": CHUNK.text}],
        }
        checked = check_answer(output(record), {"S1": CHUNK, "S2": LIST_CHUNK, "S3": CHUNK})
        # S3 is also in S1, but the quote is verified where it was cited, so nothing moves to S1.
        self.assertEqual(checked.answer, "Retry with backoff [S2] and send the key [S3].")

    def test_wrong_label_stays_refused_when_ambiguous_or_absent(self):
        twin = Chunk("runbook::chunk-1", "runbook", LIST_CHUNK.text, "wiki", None, 100, 260)
        moved = {"status": "answer", "answer": "Retry with backoff. [S1]",
                 "citations": [{"source": "S1", "quote": "Retry with exponential backoff and jitter."}]}
        self.assertEqual(check_answer(output(moved), {"S1": CHUNK, "S2": LIST_CHUNK, "S3": twin}).reason,
                         "quote_not_in_source")
        absent = {**moved, "citations": [{"source": "S1", "quote": "Retry with linear backoff and jitter."}]}
        self.assertEqual(check_answer(output(absent), {"S1": CHUNK, "S2": LIST_CHUNK}).reason,
                         "quote_not_in_source")

    def test_a_label_split_across_two_sources_keeps_its_marker(self):
        other = Chunk("faq::chunk-0", "faq", "Rotate signing keys every ninety days at minimum.",
                      "wiki", None, 0, 49)
        record = {
            "status": "answer",
            "answer": "Rotate keys and retry with backoff. [S1]",
            "citations": [{"source": "S1", "quote": "Retry with exponential backoff and jitter."},
                          {"source": "S1", "quote": "Rotate signing keys every ninety days"}],
        }
        checked = check_answer(output(record), {"S1": CHUNK, "S2": LIST_CHUNK, "S3": other})
        self.assertEqual(checked.reason, "citation_markers_do_not_match")

    def test_a_spliced_quote_counts_as_its_verified_pieces(self):
        record = {**valid_record(), "citations": [
            {"source": "S1", "quote": "Create a replacement key ... then revoke the old key."}]}
        checked = check_answer(output(record), {"S1": CHUNK})
        self.assertEqual(checked.status, "answer")
        self.assertEqual([(c["quote"], c["repair"]) for c in checked.citations],
                         [("Create a replacement key", "split"), ("then revoke the old key.", "split")])

    def test_a_splice_cannot_hide_a_crop_a_short_piece_or_add_citations(self):
        for quote, text in [
            ("The service is ... available in us-east", "The service is not currently available in us-east."),
            ("Acme response time ... is 4 hours", "Acme response time is 9 hours. Globex is 4 hours."),
            ("Create a replacement key ... clients ... revoke the old key", CHUNK.text),
        ]:
            with self.subTest(quote=quote):
                chunk = Chunk("c", "d", text, "wiki", None, 0, len(text))
                record = {"status": "answer", "answer": "Answer. [S1]",
                          "citations": [{"source": "S1", "quote": quote}]}
                self.assertEqual(check_answer(output(record), {"S1": chunk}).reason, "quote_not_in_source")
        many = {**valid_record(), "citations": [{"source": "S1", "quote": CHUNK.text}] * 3 + [
            {"source": "S1", "quote": "Create a replacement key ... then revoke the old key."}]}
        self.assertEqual(check_answer(output(many), {"S1": CHUNK}).reason, "quote_not_in_source")


class ContextTests(unittest.TestCase):
    def test_budget_keeps_whole_passages_and_skips_overflow(self):
        large = Chunk("large", "large", "irrelevant " * 2000, "wiki", None, 0, 22000)
        prompt = prepare_prompt(
            "How do I rotate a key?", [(large, .9), (CHUNK, .8), (CHUNK, .7)],
            render=lambda system, user: system + "\n" + user,
            count_tokens=lambda text: len(text.split()), max_prompt_tokens=500,
        )
        self.assertEqual(prompt.sources, {"S1": CHUNK})
        self.assertLessEqual(prompt.prompt_tokens, 500)
        self.assertIn(CHUNK.text, prompt.text)
        self.assertNotIn("irrelevant", prompt.text)

    def test_query_instruction_is_not_added_to_documents(self):
        encoder = LocalEmbedder()
        seen = []
        encoder.embed_texts = lambda texts: seen.extend(texts) or [[1., 0.]]
        encoder.embed_query("rotate a key")
        encoder.embed_texts(["document content"])
        self.assertEqual(seen, [QUERY_INSTRUCTION + "rotate a key", "document content"])


class CitationRetryTests(unittest.TestCase):
    def request(self, record):
        first = output(record)
        return citation_retry_request(first, check_answer(first, {"S1": CHUNK}), {"S1": CHUNK})

    def test_only_evidence_failures_qualify(self):
        answer = valid_record()["answer"]
        self.assertEqual(self.request({"status": "answer", "answer": answer}).kind, "missing_citations")
        self.assertEqual(self.request({"status": "answer", "answer": answer, "citations": []}).kind,
                         "missing_citations")
        long = {"status": "answer", "answer": answer, "citations": [{"source": "S1", "quote": "x" * 301}]}
        self.assertEqual(self.request(long).kind, "quote_too_long")
        absent = {"status": "answer", "answer": answer,
                  "citations": [{"source": "S1", "quote": "Revoke the old key before anything else."}]}
        self.assertEqual(self.request(absent).kind, "quote_not_in_source")
        for record in (
            {"status": "answer", "answer": "No markers here.", "citations": []},
            {"status": "answer", "answer": "Unknown source [S7]."},
            {**valid_record(), "citations": [{"source": "S1", "quote": "too short"}]},
            {**valid_record(), "citations": [valid_record()["citations"][0]] * 5},
            {"status": "insufficient_evidence"},
            # Every quote exists, but splitting the last one would make five citations.
            {**valid_record(), "citations": [valid_record()["citations"][0]] * 3 + [
                {"source": "S1", "quote": "Create a replacement key ... then revoke the old key."}]},
        ):
            with self.subTest(record=record):
                self.assertIsNone(self.request(record))

    def test_missing_quote_problem_names_every_bad_quote(self):
        sources = {"S1": CHUNK, "S2": LIST_CHUNK}
        record = {"status": "answer", "answer": "Rotate, then retry. [S1][S2]", "citations": [
            {"source": "S1", "quote": "Revoke the old key before anything else."},
            {"source": "S2", "quote": "Retry with exponential backoff and jitter."},
            {"source": "S2", "quote": "Use an idempotency key ... never retry twice."},
        ]}
        first = output(record)
        problem = citation_retry_request(first, check_answer(first, sources), sources).problem
        self.assertIn('The quote for S1, "Revoke the old key before anything else."', problem)
        self.assertIn('never retry twice.", is not exact text from S2 or any other source '
                      '(it joins separate pieces with "...")', problem)
        self.assertNotIn("exponential", problem)  # verified quotes are not reported
        self.assertIn("each claim for [S1], [S2]", problem)

    def test_retry_check_uses_the_original_answer(self):
        retry = output({"citations": [{"source": "S1", "quote": CHUNK.text}]})
        checked = check_citation_retry(retry, "Revoke the old key. [S1]", {"S1": CHUNK})
        self.assertEqual((checked.status, checked.answer), ("answer", "Revoke the old key. [S1]"))
        refused = check_citation_retry(output({"status": "insufficient_evidence"}), "A [S1]", {"S1": CHUNK})
        self.assertEqual(refused.reason, "model_reported_insufficient_evidence")
        unmarked = check_citation_retry(retry, "No marker at all.", {"S1": CHUNK})
        self.assertEqual(unmarked.reason, "citation_markers_do_not_match")


class FakeGenerator:
    model_name = "test-generator"
    revision = "test-revision"
    max_new_tokens = 512
    max_prompt_tokens = 4096

    def __init__(self):
        self.warmups = 0
        self.calls = 0
        self.record = valid_record()
        self.queue = []  # when set, outputs are returned in order (first attempt, retry)
        self.sources = {"S1": CHUNK}
        self.retry_requests = []

    def warmup(self):
        self.warmups += 1

    def prepare(self, question, passages):
        return PreparedPrompt("test prompt", self.sources, 160)

    def prepare_citation_retry(self, question, sources, retry):
        self.retry_requests.append(retry)
        return PreparedPrompt("retry prompt", sources, 200)

    def generate(self, prompt, on_progress=None):
        self.calls += 1
        return output(self.queue.pop(0) if self.queue else self.record)


class PipelineTests(unittest.TestCase):
    def make_pipeline(self):
        self.warmups = 0

        def warmup():
            self.warmups += 1

        session = SimpleNamespace(
            embedder=SimpleNamespace(warmup=warmup, device="test"),
            search=lambda question, top_k: [(CHUNK, .8)],
            metadata={"model": "test-embedding", "corpus_sha256": "corpus-version"},
            last_timings={"embedding_ms": 0.1, "vector_search_ms": 0.2},
        )
        return RagPipeline(session, FakeGenerator())

    def retry_pipeline(self, *records):
        pipeline = self.make_pipeline()
        pipeline.citation_retry = True
        pipeline.generator.queue = list(records)
        return pipeline

    def test_citation_retry_adds_quotes_and_keeps_the_answer(self):
        no_citations = {"status": "answer", "answer": valid_record()["answer"]}
        # The retry also rewrites the answer; only its citations may be used.
        retry = {"status": "answer", "answer": "Something else [S1]", "citations": valid_record()["citations"]}
        result = self.retry_pipeline(no_citations, retry).ask("How do I rotate a key?")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["answer"], valid_record()["answer"])
        self.assertEqual(result["citation_retry"]["kind"], "missing_citations")
        self.assertEqual(result["citation_retry"]["initial_reason"], "missing_or_excess_citations")
        self.assertEqual(result["citation_retry"]["outcome"], "citation_quotes_valid")
        self.assertEqual(result["metrics"]["generation_calls"], 2)
        self.assertEqual(result["metrics"]["output_tokens"], 90)
        self.assertEqual(result["raw_generation"], json.dumps(no_citations))

    def test_citation_retry_shortens_an_overlong_quote(self):
        long_quote = {**valid_record(), "citations": [{"source": "S1", "quote": CHUNK.text * 5}]}
        retry = {"citations": [{"source": "S1", "quote": "update clients, then revoke the old key."}]}
        pipeline = self.retry_pipeline(long_quote, retry)
        result = pipeline.ask("How do I rotate a key?")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["citation_retry"]["kind"], "quote_too_long")
        self.assertIn("S1 was 330 characters", pipeline.generator.retry_requests[0].problem)

    def test_failed_citation_retry_keeps_the_first_refusal_reason(self):
        no_citations = {"status": "answer", "answer": valid_record()["answer"]}
        retry = {"citations": [{"source": "S1", "quote": "Revoke the old key before anything else."}]}
        result = self.retry_pipeline(no_citations, retry).ask("How do I rotate a key?")
        self.assertEqual(result["status"], "refusal")
        self.assertEqual(result["reason"], "missing_or_excess_citations")
        self.assertEqual(result["citation_retry"]["outcome"], "quote_not_in_source")
        self.assertEqual(result["metrics"]["generation_calls"], 2)

    def test_citation_retry_replaces_a_quote_that_is_not_in_the_source(self):
        wrong_quote = {**valid_record(), "citations": [{"source": "S1", "quote": "Revoke the old key before anything else."}]}
        retry = {"citations": [{"source": "S1", "quote": "update clients, then revoke the old key."}]}
        pipeline = self.retry_pipeline(wrong_quote, retry)
        result = pipeline.ask("How do I rotate a key?")
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["answer"], valid_record()["answer"])
        self.assertEqual(result["citation_retry"]["kind"], "quote_not_in_source")
        self.assertEqual(result["citation_retry"]["initial_reason"], "quote_not_in_source")
        self.assertIn('"Revoke the old key before anything else."', pipeline.generator.retry_requests[0].problem)

    def test_citation_retry_is_off_by_default_and_skips_other_failures(self):
        no_citations = {"status": "answer", "answer": valid_record()["answer"]}
        pipeline = self.make_pipeline()
        pipeline.generator.queue = [no_citations]
        result = pipeline.ask("How do I rotate a key?")
        self.assertIsNone(result["citation_retry"])
        self.assertEqual(pipeline.generator.calls, 1)
        unmarked = {"status": "answer", "answer": "Rotate the key.", "citations": valid_record()["citations"]}
        pipeline = self.retry_pipeline(unmarked)
        result = pipeline.ask("How do I rotate a key?")
        self.assertEqual(result["reason"], "citation_markers_do_not_match")
        self.assertIsNone(result["citation_retry"])
        self.assertEqual(pipeline.generator.calls, 1)
        abstained = self.retry_pipeline({"status": "insufficient_evidence"})
        self.assertIsNone(abstained.ask("How do I rotate a key?")["citation_retry"])
        self.assertEqual(abstained.generator.calls, 1)

    def test_reuse_models_and_measure_both_answer_and_refusal(self):
        pipeline = self.make_pipeline()
        answered = pipeline.ask("How do I rotate a key?")
        pipeline.generator.record = {"status": "insufficient_evidence"}
        refused = pipeline.ask("How do I reset a Gmail password?")
        self.assertEqual(answered["route"], "single_pass")
        self.assertEqual(refused["route"], "refusal")
        self.assertEqual(pipeline.generator.warmups, 1)
        self.assertEqual(self.warmups, 1)
        self.assertEqual(pipeline.generator.calls, 2)
        for result in (answered, refused):
            self.assertEqual(result["metrics"]["output_tokens"], 45)
            self.assertIsNone(result["metrics"]["cost_usd"])
            self.assertGreaterEqual(result["metrics"]["total_ms"], 0)
            self.assertEqual(result["models"]["corpus_sha256"], "corpus-version")
            self.assertIn("startup excluded", format_result(result))

    def test_no_context_skips_generation_and_reports_zero_usage(self):
        pipeline = self.make_pipeline()
        pipeline.generator.sources = {}
        result = pipeline.ask("A question")
        self.assertEqual(result["reason"], "no_usable_context")
        self.assertEqual(result["metrics"]["generation_calls"], 0)
        self.assertEqual(result["metrics"]["output_tokens"], 0)
        self.assertEqual(pipeline.generator.calls, 0)

    def test_bad_input_does_not_load_models(self):
        pipeline = self.make_pipeline()
        with self.assertRaises(ValueError):
            pipeline.ask(" ")
        with self.assertRaises(ValueError):
            pipeline.ask("question", top_k=0)
        self.assertEqual(pipeline.generator.warmups, 0)


if __name__ == "__main__":
    unittest.main()
