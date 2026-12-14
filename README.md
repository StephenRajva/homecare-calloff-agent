# Home-Care Call-Off Recovery Agent

![tests](https://github.com/StephenRajva/homecare-calloff-agent/actions/workflows/ci.yml/badge.svg)

When a caregiver calls off a visit, a US home-care agency has minutes to find a replacement who is **qualified, available, speaks the client's language, fits the client's preferences, doesn't run into overtime and ideally already knows the client**. Missed visits hurt clients and the agency's revenue. This project is an **AI agent with a scheduling engine and an eval harness** that handles that job: it finds and ranks replacements, offers the visit by SMS, assigns it, or escalates to a human coordinator, and it **cannot break a hard rule or leak patient data to the model**.

**Author:** Stephen Raj V.A. · [LinkedIn](https://linkedin.com/in/stephenrajva)

> Agency, caregivers, clients and scenarios are **synthetic** (generated with fixed seeds in `src/carepilot/synthetic.py`); names, addresses and 555 phone numbers are fake.

## How it works

```
call-off ─> Agent loop (max 8 steps, audit trail)
              │  tools: get_shift · find_candidates · check_rules · draft_sms · assign_shift · escalate
              │  brain: ClaudePolicy (Anthropic tool use, if ANTHROPIC_API_KEY) or RulePolicy (deterministic)
              ▼
         Scheduling engine ── hard rules (9) ── soft score (continuity 35 · distance 30 · overtime cost 20 · reliability 15)
              │                 batch assignment: nearest | greedy | optimal (Hungarian, per overlapping group)
         Guardrails: assign_shift re-checks every rule · PHI redactor on all LLM traffic · no-decision -> escalate
```

| Piece | File | Notes |
|---|---|---|
| Hard rules | `matching.violations` | credential ladder (Companion < HHA < CNA < LPN), availability window, double booking, weekly-hours cap, language, gender preference, pets, smoke-free home, not the caregiver who called off |
| Ranking | `matching.score` | haversine distance, continuity of care, incremental overtime cost (1.5x after 40 h), reliability; score breakdown returned to the agent |
| Batch assignment | `matching.assign_optimal` | several visits lose their caregivers at once; visits are grouped by time overlap and each group solved exactly with the Hungarian algorithm (`scipy.optimize.linear_sum_assignment`) |
| Agent | `agent.py` | tool specs in Anthropic's tool-use format; the loop executes tool calls, records an audit trail, stops on assign/escalate, and escalates if the model never decides |
| Privacy | `privacy.py` | redacts names (stable tokens like CLIENT_CL012), phones, emails, SSNs, Medicare IDs, dates of birth and street addresses before any text goes to an LLM; restores names locally |
| Intake extraction | `intake.py` | free-text care notes -> required level, language, gender preference, pets, smoke-free, hours (handles negations like "does not speak Spanish", "no pets") |
| Evals | `evals/run_evals.py` | strategy comparison, agent end-to-end, intake field accuracy -> `evals/results.md` |

## Eval results ([evals/results.md](evals/results.md))

300 scenarios where 1-8 morning visits lose their caregivers at once (1,306 visits), 90 caregivers, 110 clients:

| Strategy | Visits filled | Hard-rule violations | Continuity of care | Avg miles |
|---|---|---|---|---|
| Nearest free caregiver (what a rushed coordinator does) | 100% | **63.6%** | 1.8% | 4.3 |
| Greedy best score | 92.6% | 0% | 17.1% | 9.5 |
| **Optimal batch (Hungarian)** | **94.0%** | **0%** | **17.6%** | 9.6 |

- "Nearest" looks like it fills everything, but almost two-thirds of those assignments send the wrong person (wrong credential, language, pets, smoking, overtime cap...).
- The optimiser fills **18 more visits** than greedy on the same data by not spending scarce caregivers (e.g. the only Spanish-speaking CNA) on visits others could cover; both run in about 1 ms per scenario.
- **Agent end to end:** 150 call-offs -> 89.3% covered automatically, 10.7% escalated with a reason, **0 rule violations**, median 4 tool calls.
- **Intake extraction:** 20 labelled notes, 100% field accuracy after fixing the one miss the first run found ("Gentleman caregiver requested"). The set is small and was used during development, so treat it as a regression test, not a benchmark.

## Run it

```bash
pip install -r requirements.txt
python demo.py                    # cover one call-off and print the audit trail
python evals/run_evals.py         # regenerate evals/results.md
pytest -q                         # 27 tests

export ANTHROPIC_API_KEY=...      # optional: the same loop then runs on Claude (CAREPILOT_MODEL to change model)
python demo.py
```

The Claude path is tested with recorded tool-use responses (`test_claude_policy_tool_loop_with_recorded_responses`), including a check that no client name reaches the model; the eval numbers above come from the deterministic rule policy.

Example audit trail (`python demo.py`):
```
1. get_shift({"shift_id": "S000-0"}) -> {... "required_level": "HHA", "language": "Spanish", ...}
2. find_candidates({"shift_id": "S000-0", "top": 5}) -> [{"caregiver_id": "CG029", "score": 50.35, "miles": 12.0, ...}]
3. draft_sms({"caregiver_id": "CG029", "text": "Hi, an open visit needs cover Mon 9:00-13:00, about 12.0 miles from you. Reply YES to accept."})
4. assign_shift({"shift_id": "S000-0", "caregiver_id": "CG029"}) -> {"ok": true}
```

## What I would build next
- Wait for the caregiver's YES/NO and fall back to the next candidate (offer cascade with a timeout), and offer to the top 3 in parallel at peak times.
- Real travel times instead of straight-line distance; EVV (electronic visit verification) and payer authorisation-hours checks as hard rules.
- Run the eval set on the Claude policy and compare cost, latency and escalation rate with the rule policy; add LLM-graded checks on SMS tone.

## Design notes
[docs/design.md](docs/design.md) · interview prep: [docs/interview-notes.md](docs/interview-notes.md)

## License
MIT
