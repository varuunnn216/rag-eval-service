import unittest

from app.schemas import Citation, RetrievedChunk
from eval.metrics import (
    citation_metrics,
    fact_coverage_score,
    faithfulness_score,
    hit_rate_at_k,
    mrr_at_k,
    ndcg_at_k,
    recall_at_k,
)


class TestEvalMetrics(unittest.TestCase):
    def test_ndcg_ignores_duplicate_retrieved_ids(self) -> None:
        self.assertEqual(ndcg_at_k(["a", "a", "b"], ["a"], 3), 1.0)
        self.assertLessEqual(ndcg_at_k(["x", "a", "a", "a"], ["a"], 4), 1.0)

    def test_retrieval_metrics_recall_mrr_ndcg(self) -> None:
        retrieved = ["c2", "c1", "c3", "c4", "c5"]
        expected = ["c1", "c4"]

        self.assertEqual(recall_at_k(retrieved, expected, 1), 0.0)
        self.assertEqual(recall_at_k(retrieved, expected, 2), 0.5)
        self.assertEqual(recall_at_k(retrieved, expected, 5), 1.0)
        self.assertEqual(hit_rate_at_k(retrieved, expected, 1), 0.0)
        self.assertEqual(hit_rate_at_k(retrieved, expected, 2), 1.0)
        self.assertEqual(mrr_at_k(retrieved, expected, 5), 0.5)
        self.assertGreater(ndcg_at_k(retrieved, expected, 5), 0.6)

    def test_fact_coverage_and_citation_metrics(self) -> None:
        ans = "HNSW uses m = 16 and ef_construction = 64 by default [1]."
        score = fact_coverage_score(ans, ["16", "64", "ef_construction"], should_abstain=False, abstained=False)
        self.assertEqual(score, 1.0)

        citations = [
            Citation(
                citation_number=1,
                chunk_id="doc_pg::chunk_002",
                document_id="doc_pg",
                document_title="pgvector",
                source="pg.md",
                quote="m = 16 and ef_construction = 64",
            )
        ]
        cit_m = citation_metrics(citations, ["doc_pg::chunk_002"], should_abstain=False, abstained=False)
        self.assertEqual(cit_m["citation_precision"], 1.0)
        self.assertEqual(cit_m["citation_recall"], 1.0)

        chunks = [
            RetrievedChunk(
                chunk_id="doc_pg::chunk_002",
                document_id="doc_pg",
                document_title="pgvector",
                source="pg.md",
                chunk_index=2,
                heading="HNSW",
                content="HNSW uses m = 16 and ef_construction = 64 by default.",
            )
        ]
        faith = faithfulness_score(ans, citations, chunks, abstained=False)
        self.assertEqual(faith, 1.0)


class TestCitationMetricsDistinctChunks(unittest.TestCase):
    @staticmethod
    def _cite(num: int, chunk_id: str) -> Citation:
        return Citation(
            citation_number=num,
            chunk_id=chunk_id,
            document_id=chunk_id.split("::")[0],
            document_title="doc",
            source="doc.md",
            quote="q",
        )

    def test_repeated_citations_of_one_chunk_count_once(self) -> None:
        citations = [self._cite(1, "d::right"), self._cite(2, "d::right"), self._cite(3, "d::wrong")]
        m = citation_metrics(citations, ["d::right"], should_abstain=False, abstained=False)
        self.assertEqual(m["citation_precision"], 0.5)
        self.assertEqual(m["citation_recall"], 1.0)

        citations = [self._cite(1, "d::right"), self._cite(2, "d::wrong"), self._cite(3, "d::wrong")]
        m = citation_metrics(citations, ["d::right", "d::other"], should_abstain=False, abstained=False)
        self.assertEqual(m["citation_precision"], 0.5)
        self.assertEqual(m["citation_recall"], 0.5)


class TestTopKGuard(unittest.TestCase):
    def test_negative_k_is_rejected_by_every_ranking_metric(self) -> None:
        from eval.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

        for fn in (recall_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k):
            with self.subTest(metric=fn.__name__):
                with self.assertRaises(ValueError):
                    fn(["c1", "c2", "c3"], ["c3"], -1)

    def test_zero_k_scores_zero_when_answers_are_expected(self) -> None:
        from eval.metrics import hit_rate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

        for fn in (recall_at_k, hit_rate_at_k, mrr_at_k, ndcg_at_k):
            with self.subTest(metric=fn.__name__):
                self.assertEqual(fn(["c1"], ["c1"], 0), 0.0)


class TestNumericTokenMatching(unittest.TestCase):
    def _chunk(self, content: str) -> RetrievedChunk:
        return RetrievedChunk(
            chunk_id="d::c1",
            document_id="d",
            document_title="Doc",
            source="d.md",
            chunk_index=0,
            heading="Policy",
            content=content,
        )

    def _citation(self) -> Citation:
        return Citation(
            citation_number=1,
            chunk_id="d::c1",
            document_id="d",
            document_title="Doc",
            source="d.md",
            quote="",
        )

    def test_fact_coverage_ignores_blank_key_facts(self) -> None:
        for answer in ("It takes 12 days.", "It takes 12 days"):
            with self.subTest(answer=answer):
                self.assertEqual(
                    fact_coverage_score(answer, ["", "  ", " 12 days "], should_abstain=False, abstained=False),
                    1.0,
                )
        self.assertEqual(fact_coverage_score("No facts here.", ["", " "], should_abstain=False, abstained=False), 1.0)
        self.assertEqual(fact_coverage_score("It takes 3 days.", ["", "12 days"], should_abstain=False, abstained=False), 0.0)

    def test_fact_coverage_does_not_match_number_by_prefix(self) -> None:
        self.assertEqual(
            fact_coverage_score("Refunds take 120 days.", ["12 days"], should_abstain=False, abstained=False),
            0.0,
        )
        self.assertEqual(
            fact_coverage_score("Refunds take 12 days.", ["12 days"], should_abstain=False, abstained=False),
            1.0,
        )

    def test_fact_coverage_whole_phrase_must_not_be_part_of_a_longer_number(self) -> None:
        self.assertEqual(
            fact_coverage_score("Refunds take 112 days.", ["12 days"], should_abstain=False, abstained=False),
            0.0,
        )
        self.assertEqual(
            fact_coverage_score("Version 2.10 shipped.", ["2.1"], should_abstain=False, abstained=False),
            0.0,
        )
        self.assertEqual(
            fact_coverage_score("It took (12 days).", ["12 days"], should_abstain=False, abstained=False),
            1.0,
        )

    def test_fact_coverage_still_prefix_matches_words(self) -> None:
        self.assertEqual(
            fact_coverage_score("The table is indexed nightly.", ["indexing"], should_abstain=False, abstained=False),
            1.0,
        )

    def test_faithfulness_rejects_number_not_in_cited_chunk(self) -> None:
        chunks = [self._chunk("Buffers default to 20480 bytes.")]
        score = faithfulness_score("Buffers default to 2048 bytes [1].", [self._citation()], chunks, abstained=False)
        self.assertLess(score, 1.0)

        exact = faithfulness_score("Buffers default to 20480 bytes [1].", [self._citation()], chunks, abstained=False)
        self.assertEqual(exact, 1.0)


class TestShortAndAlphanumericTokenMatching(unittest.TestCase):
    def _score(self, answer: str, fact: str) -> float:
        return fact_coverage_score(answer, [fact], should_abstain=False, abstained=False)

    def test_short_word_is_not_prefix_matched(self) -> None:
        # "no" must not be supported by "not" (that would invert the fact).
        self.assertEqual(self._score("Pets are not allowed.", "no pets"), 0.0)
        self.assertEqual(self._score("Pets: no, never.", "no pets"), 1.0)

    def test_alphanumeric_tokens_must_match_exactly(self) -> None:
        self.assertEqual(self._score("Supports the 5ghz band.", "5g"), 0.0)
        self.assertEqual(self._score("Runs on v20 firmware.", "v2 firmware"), 0.0)
        self.assertEqual(self._score("Needs 2gbps uplink.", "2gb"), 0.0)
        self.assertEqual(self._score("Runs on v2 firmware.", "v2 firmware"), 1.0)

    def test_three_letter_words_still_prefix_match(self) -> None:
        self.assertEqual(self._score("Set the maximum to ten.", "max"), 1.0)


if __name__ == "__main__":
    unittest.main()
