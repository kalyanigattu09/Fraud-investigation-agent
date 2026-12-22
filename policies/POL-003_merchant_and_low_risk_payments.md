# [SAMPLE POLICY] POL-003: Merchant Payments and Low-Risk Transaction Types

> **SAMPLE DATA NOTICE:** This document is a synthetic example written solely for a student AI/ML portfolio project using PaySim data. It does NOT represent any real financial institution's policy.

## 1. Merchant Zero Balance Is Normal
Destination accounts starting with `M` represent merchants in PaySim `PAYMENT` transactions. Merchant destination balances (`oldbalanceDest` and `newbalanceDest`) are always recorded as `0.0` in this dataset due to simulator design. Investigators MUST NOT treat `oldbalanceDest == 0` on a merchant (`M*`) account as a suspicious signal.

## 2. Low-Risk Types (`PAYMENT`, `CASH_IN`, `DEBIT`)
`PAYMENT`, `CASH_IN`, and `DEBIT` transactions have zero observed fraud in the PaySim dataset. When the classifier risk score is low (`< 0.30`) and no independent anomaly is cited, these transactions should be recommended as `clear`.

## 3. Exception for High Model Score
If any low-risk transaction type unexpectedly receives a moderate or high classifier risk score (`>= 0.30`), do not auto-clear. Escalate to `review` and report the exact risk score and signals returned by the scoring tool.
