# RAG Evaluation Harness Report (11-Question `hard_questions_held_out`)

| Run detail | Value |
| :--- | :--- |
| Date | 2026-12-31T18:48:18+00:00 |
| Commit | 655064ab2331 |
| Answer model | gemini-3.5-flash-lite |
| Judge model | gemini-3.5-flash-lite |
| Reranker requested | cross-encoder |
| Cross-encoder device | cpu |
| Embeddings | gemini-embedding-001 |
| Search backend | postgres |
| Corpus | 11 documents, 71 chunks |
| Answer model versions returned | gemini-3.5-flash-lite (19) |
| Judge model versions returned | gemini-3.5-flash-lite (8) |
| Answers | 19 API calls, 0 from cache |
| Judge verdicts | 8 API calls, 0 from cache |

## 1. Retrieval & Answer Accuracy Ablation Scorecard

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Answer Accuracy | Faithfulness (answered only) | Wrong Refusals | Citation Recall | Abstention Acc | Retrieval Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (RRF) + Rerank** | 59.1% | 77.3% | 86.4% | 0.927 | 0.849 | 36.4% | 82.0% | 7/11 | 36.4% | 0.0% | 1058.03 |

## 2. Breakdown by Question Category (`Hybrid (RRF) + Rerank`)

| Category | Questions | Recall@5 | MRR@5 | Answer Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `cross_document` | 8 | 81.2% | 0.900 | 37.5% |
| `partly_answerable` | 3 | 100.0% | 1.000 | 33.3% |

## 3. LLM Judge

Faithfulness is the average share of an answer's claims that its context supports, over answered questions. Correctness covers answerable questions; a refusal counts as wrong.

| Configuration | Faithfulness | Correct | Partial | Wrong | Wrong because refused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hybrid (RRF) + Rerank | 100.0% | 4/11 | 0/11 | 7/11 | 7 |

By category (`Hybrid (RRF) + Rerank`):

| Category | Correct | Partial | Wrong |
| :--- | :---: | :---: | :---: |
| `cross_document` | 3/8 | 0/8 | 5/8 |
| `partly_answerable` | 1/3 | 0/3 | 2/3 |

## Run details by configuration

| Configuration | Reranker actually used (questions) | Answers cut off | Date | Commit |
| :--- | :--- | :---: | :--- | :--- |
| Hybrid (RRF) + Rerank | cross-encoder (11) | 0 | 2026-12-31T18:48:18+00:00 | 655064ab2331 |

Hybrid (RRF) + Rerank: 9 questions needed a second answer attempt. Refusals: 1 by the score threshold (no model call), 6 by the model.
