# [SAMPLE POLICY] POL-002: Recipient Fan-In History and Sparse Sender Data

> **SAMPLE DATA NOTICE:** This document is a synthetic example written solely for a student AI/ML portfolio project using PaySim data. It does NOT represent any real financial institution's policy.

## 1. Recipient Fan-In Velocity
Because PaySim recipient accounts (`nameDest`) frequently appear across multiple transactions, investigators may examine read-only recipient history: total inbound transaction count, count of `TRANSFER` and `CASH_OUT` inflows, total volume received, and how many distinct senders (`nameOrig`) paid the recipient. Unusually high fan-in or sudden bursts of large inbound transfers to a customer destination (`C*`) support escalating a case to `review`.

## 2. Non-Merchant Zero Destination Balance
For a customer recipient account (`nameDest` starting with `C`), an `oldbalanceDest` of `0` on a large incoming `TRANSFER` may indicate a newly created or mule-style drop account. Treat this as a supporting risk signal when combined with a high classifier score or exact drain — never as standalone proof of fraud.

## 3. Sparse Sender History Limitation
In PaySim, sender accounts (`nameOrig`) are over 99.8% unique across the entire dataset. Investigators MUST note when prior sender history is unavailable (0 prior rows in SQLite) instead of fabricating past sender behavior, spending averages, or device history.
