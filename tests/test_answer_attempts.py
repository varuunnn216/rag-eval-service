"""Each answer records how many model calls it took, and whether a refusal came from the threshold or the model."""

from __future__ import annotations

import unittest
from unittest import mock

from app.generation import generator
from app.generation.generator import ABSTENTION_MESSAGE, LLMResult, answer_question
from app.schemas import AskRequest, AskResponse, RetrievedChunk
from eval import runner

REFUSAL = LLMResult(ABSTENTION_MESSAGE, 1, 1, "STOP")
ANSWER = LLMResult("Fact 1 concerns topic1 [1].", 1, 5, "STOP")


def _chunk(n: int, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=f"doc::chunk_{n:03d}", document_id="doc", document_title="Doc", source="doc.md",
        chunk_index=n, heading="H", content=f"Fact {n} concerns topic{n}.", rerank_score=score, final_score=score,
    )


class AnswerQuestionTests(unittest.TestCase):
    def ask(self, scores, *replies, question="What does fact 1 concern?"):
        caller = mock.Mock(side_effect=list(replies))
        chunks = [_chunk(n, s) for n, s in enumerate(scores, start=1)]
        with mock.patch.object(
            generator, "retrieve_candidates_with_timing", return_value=(chunks, 1.0, 1.0)
        ), mock.patch.object(generator, "_expand_with_section_neighbors", lambda c, max_total_tokens: c):
            return answer_question(AskRequest(question=question), llm_caller=caller), caller

    def test_answered_first_time(self) -> None:
        resp, _ = self.ask((0.9, 0.3), ANSWER)
        self.assertEqual((resp.abstained, resp.answer_attempts, resp.refusal_source), (False, 1, None))

    def test_answered_on_the_adaptive_retry(self) -> None:
        resp, caller = self.ask((0.9, 0.3), REFUSAL, ANSWER)
        self.assertEqual((resp.abstained, resp.answer_attempts, resp.refusal_source), (False, 2, None))
        self.assertEqual(caller.call_count, 2)

    def test_model_refused_both_times(self) -> None:
        resp, _ = self.ask((0.9, 0.3), REFUSAL, REFUSAL)
        self.assertEqual((resp.abstained, resp.answer_attempts, resp.refusal_source), (True, 2, "model"))

    def test_model_refused_with_no_retry_possible(self) -> None:
        resp, _ = self.ask((0.9,), REFUSAL)
        self.assertEqual((resp.abstained, resp.answer_attempts, resp.refusal_source), (True, 1, "model"))

    def test_threshold_refusal_makes_no_model_call(self) -> None:
        resp, caller = self.ask((0.01, 0.005), ANSWER, question="Who won the regatta in 1897?")
        self.assertEqual((resp.abstained, resp.answer_attempts, resp.refusal_source), (True, 0, "threshold"))
        caller.assert_not_called()


def _question(qid: str, should_abstain: bool = False) -> dict:
    return {
        "id": qid, "question": f"{qid}?", "expected_chunk_ids": [] if should_abstain else ["c1"],
        "key_facts": [], "should_abstain": should_abstain,
    }


def _response(attempts: int, source=None) -> AskResponse:
    return AskResponse(
        question="q", answer=ABSTENTION_MESSAGE if source else "Words", abstained=bool(source),
        answer_attempts=attempts, refusal_source=source, effective_settings={"reranker_used": "lexical"},
    )


class ReportTests(unittest.TestCase):
    def test_each_question_and_the_run_record_attempts_and_refusal_source(self) -> None:
        dataset = [_question("a"), _question("b"), _question("c"), _question("t1", True), _question("t2", True)]
        responses = [_response(1), _response(2), _response(2, "model"), _response(0, "threshold"), _response(1, "model")]
        with mock.patch.object(runner, "answer_question", side_effect=responses):
            run = runner.evaluate_configuration(dataset, "hybrid", True)
        rows = {q["id"]: (q["answer_attempts"], q["refusal_source"]) for q in run["questions"]}
        self.assertEqual(rows, {"a": (1, None), "b": (2, None), "c": (2, "model"), "t1": (0, "threshold"), "t2": (1, "model")})
        self.assertEqual(run["second_tries"], 2)
        self.assertEqual(run["refusal_sources"], {"model": 2, "threshold": 1})

        metadata = {
            "answerer": "gemini", "date": "d", "commit": "c", "answer_model": "m", "judge_model": None,
            "reranker_requested": "cross-encoder", "embeddings": "e", "search_backend": "postgres",
            "corpus_documents": 1, "corpus_chunks": 2, "question_set": "golden_only",
            "configs": {"hybrid_rrf_rerank": {"date": "d", "commit": "c"}},
        }
        text = runner.format_markdown_report({"hybrid_rrf_rerank": run}, metadata)
        self.assertIn(
            "Hybrid (RRF) + Rerank: 2 questions needed a second answer attempt. Refusals: "
            "1 by the score threshold (no model call), 2 by the model.",
            text,
        )

if __name__ == "__main__":
    unittest.main()
