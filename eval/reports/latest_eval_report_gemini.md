# RAG Evaluation Harness Report (72-Question Golden Dataset)

| Run detail | Value |
| :--- | :--- |
| Date | 2026-12-31T18:09:29+00:00 |
| Commit | 3028940f619e |
| Answer model | gemini-3.5-flash-lite |
| Judge model | gemini-3.5-flash-lite |
| Reranker requested | cross-encoder |
| Cross-encoder device | cpu |
| Embeddings | gemini-embedding-001 |
| Search backend | postgres |
| Corpus | 11 documents, 71 chunks |
| Answer model versions returned | gemini-3.5-flash-lite (60), not recorded (9) |
| Judge model versions returned | gemini-3.5-flash-lite (114) |
| Answers | 13 API calls, 56 from cache |
| Judge verdicts | 18 API calls, 96 from cache |

## 1. Retrieval & Answer Accuracy Ablation Scorecard

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Answer Accuracy | Faithfulness (answered only) | Wrong Refusals | Citation Recall | Abstention Acc | Retrieval Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (RRF) + Rerank** | 87.0% | 98.3% | 100.0% | 0.978 | 0.983 | 86.1% | 89.3% | 2/59 | 94.9% | 100.0% | 1078.87 |

## 2. Breakdown by Question Category (`Hybrid (RRF) + Rerank`)

| Category | Questions | Recall@5 | MRR@5 | Answer Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `exact_lookup` | 21 | 100.0% | 1.000 | 85.3% |
| `semantic_conceptual` | 18 | 100.0% | 1.000 | 77.3% |
| `multi_hop` | 11 | 100.0% | 0.955 | 82.0% |
| `unanswerable` | 13 | N/A (Trap) | N/A (Trap) | 100.0% |
| `paraphrase` | 5 | 100.0% | 1.000 | 83.3% |
| `big_table_lookalike` | 4 | 100.0% | 0.800 | 100.0% |

## 3. LLM Judge

Faithfulness is the average share of an answer's claims that its context supports, over answered questions. Correctness covers answerable questions; a refusal counts as wrong.

| Configuration | Faithfulness | Correct | Partial | Wrong | Wrong because refused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hybrid (RRF) + Rerank | 100.0% | 55/59 | 2/59 | 2/59 | 2 |

By category (`Hybrid (RRF) + Rerank`):

| Category | Correct | Partial | Wrong |
| :--- | :---: | :---: | :---: |
| `exact_lookup` | 21/21 | 0/21 | 0/21 |
| `semantic_conceptual` | 15/18 | 1/18 | 2/18 |
| `multi_hop` | 11/11 | 0/11 | 0/11 |
| `paraphrase` | 4/5 | 1/5 | 0/5 |
| `big_table_lookalike` | 4/4 | 0/4 | 0/4 |

## Run details by configuration

| Configuration | Reranker actually used (questions) | Answers cut off | Date | Commit |
| :--- | :--- | :---: | :--- | :--- |
| Hybrid (RRF) + Rerank | cross-encoder (72) | 2 | 2026-12-31T18:09:29+00:00 | 3028940f619e |

Cut off by the 300-token limit: `q29` (Hybrid (RRF) + Rerank), `q34` (Hybrid (RRF) + Rerank).
