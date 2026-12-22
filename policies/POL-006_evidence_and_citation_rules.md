# [SAMPLE POLICY] POL-006: Evidence Grounding and Case Report Citations

> **SAMPLE DATA NOTICE:** This document is a synthetic example written solely for a student AI/ML portfolio project using PaySim data. It does NOT represent any real financial institution's policy.

## 1. Cite Every Policy Rule Used
Every case report must cite the retrieved policy chunks that support its verdict using the exact format `[POL-XXX §N]` (for example, `[POL-001 §2]` or `[POL-004 §3]`). Do not invent policy IDs that were not returned by the policy search tool.

## 2. Report Only Tool-Verified Numbers
All numbers in a case report (transaction amount, balances, `risk_score`, threshold, recipient transaction count, total inbound volume) MUST match the exact outputs returned by the risk-scoring tool, SQL history tool, or input transaction. Do not invent unavailable fields such as IP address, GPS location, device fingerprint, card BIN, merchant category code, or customer credit score.

## 3. Concise Structure
Keep every case report concise and structured with:
- Verdict (`clear`, `review`, or `block`) and human-approval status
- Short summary (1–2 sentences)
- Evidence bullets tied to tool outputs
- Policy citations (`[POL-XXX §N]`)
- Limitations / data notes (e.g., PaySim synthetic data, sparse sender history)
