# Eval results

300 call-off scenarios (1-8 overlapping morning visits each, 1306 visits), 90 caregivers, 110 clients. Synthetic data, fixed seeds.

## 1. Assignment strategies

| Strategy | visits | fill_rate_pct | rule_violation_pct | continuity_pct | avg_miles | avg_match_score | cost_per_filled_visit_usd | p95_latency_ms |
|---|---|---|---|---|---|---|---|---|
| Nearest free caregiver (baseline) | 1306 | 100.0 | 63.6 | 1.8 | 4.3 | 59.3 | 71.64 | 0.6 |
| Greedy best score | 1306 | 92.6 | 0.0 | 17.1 | 9.5 | 58.6 | 72.18 | 0.7 |
| Optimal batch (Hungarian) | 1306 | 94.0 | 0.0 | 17.6 | 9.6 | 58.7 | 71.96 | 0.7 |

## 2. Agent end to end (rule policy)

- Call-offs: 150
- Covered automatically: 89.3%
- Escalated to a coordinator: 10.7%
- Hard-rule violations in assignments: 0
- Median tool calls per call-off: 4.0

## 3. Intake extraction

20 labelled notes; all fields correct on 100.0%.

| Field | Accuracy % |
|---|---|
| required_level | 100.0 |
| language | 100.0 |
| gender_preference | 100.0 |
| has_pets | 100.0 |
| smoke_free_required | 100.0 |
| hours_per_visit | 100.0 |
