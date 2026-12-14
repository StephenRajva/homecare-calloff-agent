# Interview notes (for the author)

**Pitch:** "Call-offs are a daily pain for home-care agencies. I built an agent that covers a called-off visit: a scheduling engine enforces the hard rules and ranks replacements, an optimiser handles several call-offs at once, the agent offers, assigns or escalates through tools, a redactor keeps patient data away from the model, and an eval harness on 300 scenarios measures fill rate and proves zero rule violations."

**Be ready to explain**
- Why hard rules live in code and are re-checked in `assign_shift` (don't trust the model with invariants).
- Greedy vs Hungarian with the Spanish-speaking-caregiver example from the tests; O(n^3); why visits are grouped by time overlap.
- The agent loop: tool specs, tool_use / tool_result messages, max steps, escalation fallback, audit trail.
- What the evals show and what they don't (synthetic data; Claude policy not yet run on the full eval).
- How you'd productionise: offer cascade with timeouts, real travel time, EVV checks, monitoring of escalation rate and SMS acceptance.
- You built it with a coding agent (Claude) and reviewed and tested the code yourself: be ready to walk through any function.
