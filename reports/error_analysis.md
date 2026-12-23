# Support Ticket Triage — Evaluation & Error Analysis Report

- **Generated (UTC):** 2026-12-22T07:06:07.520597+00:00
- **Model Version:** `1.0.0`
- **Test Set Size:** 180 tickets
- **Configured Confidence Threshold:** `0.7`

## 1. Headline Metrics

| Metric | Value |
| :--- | ---: |
| Team Macro-F1 | 0.7845 |
| Priority Macro-F1 | 0.9281 |
| Urgent Recall | 0.8462 |
| Urgent Precision | 0.9565 |
| Urgent F1 | 0.8980 |
| Team Calibration ECE (10 bins) | 0.0488 |
| Team Multiclass Brier Score | 0.1225 |
| Priority Calibration ECE (10 bins) | 0.0689 |
| Latency p50 / p95 / p99 (ms) | 14.65 / 16.19 / 16.53 |

## 2. Per-Class Recall & F1 — Team

| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `account` | 0.9286 | 0.9630 | 0.9455 | 27 |
| `auth` | 0.9333 | 0.8485 | 0.8889 | 33 |
| `billing` | 0.9038 | 0.9592 | 0.9307 | 49 |
| `bugs` | 0.9750 | 0.9750 | 0.9750 | 40 |
| `other` | 0.0000 | 0.0000 | 0.0000 | 1 |
| `shipping` | 0.9667 | 0.9667 | 0.9667 | 30 |

## 3. Per-Class Recall & F1 — Priority

| Class | Precision | Recall | F1 | Support |
| :--- | ---: | ---: | ---: | ---: |
| `high` | 0.9130 | 0.9130 | 0.9130 | 46 |
| `low` | 0.9362 | 0.9778 | 0.9565 | 45 |
| `medium` | 0.9375 | 0.9524 | 0.9449 | 63 |
| `urgent` | 0.9565 | 0.8462 | 0.8980 | 26 |

## 4. Calibration Reliability Table (Team Head)

| Confidence Bin | Count | Avg Confidence | Empirical Accuracy |
| :--- | ---: | ---: | ---: |
| `[0.0, 0.1)` | 0 | 0.0000 | 0.0000 |
| `[0.1, 0.2)` | 0 | 0.0000 | 0.0000 |
| `[0.2, 0.3)` | 0 | 0.0000 | 0.0000 |
| `[0.3, 0.4)` | 0 | 0.0000 | 0.0000 |
| `[0.4, 0.5)` | 1 | 0.4105 | 0.0000 |
| `[0.5, 0.6)` | 4 | 0.5636 | 0.5000 |
| `[0.6, 0.7)` | 3 | 0.6871 | 1.0000 |
| `[0.7, 0.8)` | 5 | 0.7765 | 1.0000 |
| `[0.8, 0.9)` | 44 | 0.8676 | 0.9545 |
| `[0.9, 1.0]` | 123 | 0.9330 | 0.9512 |

## 5. Coverage-Accuracy Curve (Auto-Route vs. Human Review)

| Threshold | Auto-Route Count | Auto-Route Coverage | Human Review Rate | Auto-Route Team Acc | Auto-Route Priority Acc |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.40 | 155 | 86.11% | 13.89% | 93.55% | 93.55% |
| 0.50 | 152 | 84.44% | 15.56% | 93.42% | 95.39% |
| 0.60 | 148 | 82.22% | 17.78% | 94.59% | 95.95% |
| 0.70 | 142 | 78.89% | 21.11% | 94.37% | 96.48% |
| 0.75 | 139 | 77.22% | 22.78% | 94.24% | 96.40% |
| 0.80 | 137 | 76.11% | 23.89% | 94.16% | 96.35% |
| 0.85 | 123 | 68.33% | 31.67% | 93.50% | 96.75% |
| 0.90 | 78 | 43.33% | 56.67% | 93.59% | 97.44% |
| 0.95 | 1 | 0.56% | 99.44% | 100.00% | 100.00% |

## 6. Failure Examples (Top 5)

### Example 1: `T-1095` — Urgent priority under-predicted
- **True → Predicted Team:** `billing` → `billing`
- **True → Predicted Priority:** `urgent` → `high`
- **Confidence:** `0.4662` | **Needs Review:** `True`
- **Top Terms:** `refund`, `urgent`, `charged`, `receipt`, `reference`
- **Masked Text:** Double charged thousands of dollars - urgent refund — Our finance department needs an updated receipt for [ORDER_ID]. Reference ticket [TICKET_ID] if helpful. Call me at +[PHONE].

### Example 2: `T-1578` — Urgent priority under-predicted
- **True → Predicted Team:** `billing` → `billing`
- **True → Predicted Priority:** `urgent` → `high`
- **Confidence:** `0.4662` | **Needs Review:** `True`
- **Top Terms:** `refund`, `urgent`, `charged`, `receipt`, `reference`
- **Masked Text:** Double charged thousands of dollars - urgent refund — Our finance department needs an updated receipt for [ORDER_ID]. Reference ticket [TICKET_ID] if helpful. Call me at +[PHONE].

### Example 3: `T-2030` — Urgent priority under-predicted
- **True → Predicted Team:** `billing` → `billing`
- **True → Predicted Priority:** `urgent` → `high`
- **Confidence:** `0.4587` | **Needs Review:** `True`
- **Top Terms:** `refund`, `urgent`, `charged`, `billing`, `can`
- **Masked Text:** Double charged thousands of dollars - urgent refund — I switched plans mid-cycle and the proration looks wrong. Can you review billing history for [EMAIL] and [TICKET_ID]?

### Example 4: `T-1419` — Urgent priority under-predicted
- **True → Predicted Team:** `shipping` → `shipping`
- **True → Predicted Priority:** `urgent` → `high`
- **Confidence:** `0.3031` | **Needs Review:** `True`
- **Top Terms:** `to wrong`, `missing`, `shipped`, `wrong`, `box`
- **Masked Text:** Wrong high-value pallet shipped to wrong city — Two units were missing from the box when it arrived today. Packing ticket references [TICKET_ID].

### Example 5: `T-1109` — High-confidence priority mismatch
- **True → Predicted Team:** `billing` → `billing`
- **True → Predicted Priority:** `medium` → `low`
- **Confidence:** `0.9367` | **Needs Review:** `False`
- **Top Terms:** `card`, `receipt`, `can`, `can download`, `download`
- **Masked Text:** Where can I download last quarter's receipt? — Hi team, I see two pending charges for $1149.50 on card [CARD]. Please check [ORDER_ID] and reply to [EMAIL].

## 7. Next-Iteration Recommendations

1. **Boost Urgent Recall:** Tune a dedicated urgent probability threshold or add domain keyword features (e.g., outage, breach, unauthorized) to catch P0 tickets with lower false negatives.
2. **Metadata & Embeddings Upgrade:** Enable `--use-metadata` (channel + plan tier) and evaluate lightweight sentence embeddings for short/ambiguous tickets.
3. **Active Learning Loop:** Periodically sample human-reviewed tickets from `logs/predictions.jsonl` to expand training coverage on borderline and merged `other` classes.
