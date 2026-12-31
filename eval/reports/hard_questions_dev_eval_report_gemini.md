# RAG Evaluation Harness Report (11-Question `hard_questions_dev`)

| Run detail | Value |
| :--- | :--- |
| Date | 2026-12-31T18:44:04+00:00 |
| Commit | 655064ab2331 |
| Answer model | gemini-3.5-flash-lite |
| Judge model | gemini-3.5-flash-lite |
| Reranker requested | cross-encoder |
| Cross-encoder device | cpu |
| Embeddings | gemini-embedding-001 |
| Search backend | postgres |
| Corpus | 11 documents, 71 chunks |
| Answer model versions returned | gemini-3.5-flash-lite (16) |
| Judge model versions returned | gemini-3.5-flash-lite (16) |
| Answers | 16 API calls, 0 from cache |
| Judge verdicts | 16 API calls, 0 from cache |

## 1. Retrieval & Answer Accuracy Ablation Scorecard

| Configuration | Recall@1 | Recall@3 | Recall@5 | MRR@5 | NDCG@5 | Answer Accuracy | Faithfulness (answered only) | Wrong Refusals | Citation Recall | Abstention Acc | Retrieval Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Hybrid (RRF) + Rerank** | 59.9% | 78.0% | 85.6% | 1.000 | 0.851 | 63.6% | 73.0% | 3/11 | 61.4% | 0.0% | 1120.47 |

## 2. Breakdown by Question Category (`Hybrid (RRF) + Rerank`)

| Category | Questions | Recall@5 | MRR@5 | Answer Accuracy |
| :--- | :---: | :---: | :---: | :---: |
| `cross_document` | 8 | 80.2% | 1.000 | 62.5% |
| `partly_answerable` | 3 | 100.0% | 1.000 | 66.7% |

## 3. LLM Judge

Faithfulness is the average share of an answer's claims that its context supports, over answered questions. Correctness covers answerable questions; a refusal counts as wrong.

| Configuration | Faithfulness | Correct | Partial | Wrong | Wrong because refused |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Hybrid (RRF) + Rerank | 100.0% | 7/11 | 1/11 | 3/11 | 3 |

By category (`Hybrid (RRF) + Rerank`):

| Category | Correct | Partial | Wrong |
| :--- | :---: | :---: | :---: |
| `cross_document` | 5/8 | 1/8 | 2/8 |
| `partly_answerable` | 2/3 | 0/3 | 1/3 |

## Run details by configuration

| Configuration | Reranker actually used (questions) | Answers cut off | Date | Commit |
| :--- | :--- | :---: | :--- | :--- |
| Hybrid (RRF) + Rerank | cross-encoder (11) | 0 | 2026-12-31T18:44:04+00:00 | 655064ab2331 |

Hybrid (RRF) + Rerank: 6 questions needed a second answer attempt. Refusals: 1 by the score threshold (no model call), 2 by the model.
