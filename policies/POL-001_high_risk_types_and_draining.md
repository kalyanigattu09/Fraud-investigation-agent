# [SAMPLE POLICY] POL-001: High-Risk Transaction Types and Account Draining

> **SAMPLE DATA NOTICE:** This document is a synthetic example written solely for a student AI/ML portfolio project using PaySim data. It does NOT represent any real financial institution's policy.

## 1. High-Risk Transaction Types
In PaySim mobile-money records, fraud occurs exclusively in `TRANSFER` and `CASH_OUT` transactions. These two types carry elevated baseline risk compared to `CASH_IN`, `DEBIT`, and `PAYMENT`. However, type alone is never sufficient to block a transaction without supporting risk signals.

## 2. Exact Balance Drain Signal
An exact-balance drain occurs when `amount` is equal to `oldbalanceOrg` (for a positive starting balance), leaving the sender with an expected remaining balance of zero. Exact-balance drains on `TRANSFER` or `CASH_OUT` transactions are strong fraud indicators and warrant at least `review` — or a proposed `block` when paired with a high model risk score.

## 3. Insufficient Funds or Exceeded Balance
If `amount` exceeds `oldbalanceOrg` on a `TRANSFER` or `CASH_OUT`, investigate whether the balance record is stale or indicative of anomalous account activity. Combine with the classifier risk score and recipient history before issuing a verdict.

## 4. High-Value Transfers
Large `TRANSFER` amounts exceeding `200,000` units should receive heightened scrutiny. Do not rely on the legacy simulator flag (`isFlaggedFraud`), because it only catches a tiny fraction of suspicious transfers.
