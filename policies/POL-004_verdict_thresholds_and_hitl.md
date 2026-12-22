# [SAMPLE POLICY] POL-004: Verdict Criteria and Mandatory Human Approval

> **SAMPLE DATA NOTICE:** This document is a synthetic example written solely for a student AI/ML portfolio project using PaySim data. It does NOT represent any real financial institution's policy.

## 1. Verdict: `clear`
Recommend `clear` when:
- The model `risk_score` is below `0.30`, AND
- There is no exact-balance drain on a `TRANSFER` or `CASH_OUT`, AND
- No untrusted memo override was relied upon to lower risk.

## 2. Verdict: `review`
Recommend `review` when:
- The model `risk_score` is between `0.30` and `0.79` (inclusive), OR
- Evidence is mixed or borderline (e.g., high-value `TRANSFER` with low score, or missing context), OR
- A high-risk signal conflicts with recipient history.
Human analysts inspect `review` cases during standard triage.

## 3. Verdict: `block`
Propose `block` when:
- The model `risk_score` is `0.80` or higher, AND
- At least one supporting policy risk signal is present (such as `TRANSFER`/`CASH_OUT` exact-balance drain, high amount exceeding balance, or flagged non-merchant drop-account pattern).

## 4. Mandatory Human Approval for Every Block
An automated agent may **never** execute a final `block` autonomously. Every proposed `block` MUST pause for explicit human approval (`approve_block` or `override_to_review` / `override_to_clear`) before being finalized, and the analyst's decision must be recorded in the case report.
