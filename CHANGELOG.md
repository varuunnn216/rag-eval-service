# Changelog

All notable documentation and repository updates to `rag-eval-service` are documented in this file.

## Unreleased
- Ranking metrics (`recall@k`, `hit_rate@k`, `MRR@k`, `NDCG@k`) now raise on a negative `k` instead of silently scoring a slice from the end of the list.
- Added startup validation for chunking, retrieval and rerank settings (`Settings.validate`), with unit tests.
- Added `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/bug_report.md`, and `.github/CODEOWNERS`.

## 2026-11-18
- Added `.editorconfig`, `.gitattributes`, and `CONTRIBUTING.md`.
- Updated `eval/reports/latest_eval_report.md` heading to reflect the 72-question golden dataset.

## 2026-11-16
- Standardized `README.md` with architecture diagram and verified 72-question evaluation metrics.
- Added MIT `LICENSE` and `SECURITY.md`.
