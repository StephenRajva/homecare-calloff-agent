# Design notes

**Why rules + optimiser + agent, not just an LLM?** Credential, language and overtime rules are non-negotiable and cheap to check exactly; an LLM should never be the thing that guarantees them. The agent decides *how* to handle the situation (who to offer, what to say, when to escalate) on top of tools that enforce the rules. `assign_shift` re-checks every rule, so even a confused model cannot make an illegal assignment.

**Complexity.** Ranking one visit is O(C) caregivers x O(B) bookings for the double-booking check. The batch optimiser builds a V x C cost matrix per overlapping group and solves it with the Hungarian algorithm in O(n^3) for n = max(V, C); groups are small (visits that overlap in time), so this stays around a millisecond. Infeasible pairs get a large cost, so the solver maximises the number of filled visits first and total match quality second.

**Why group by overlap?** Visits at different times can share a caregiver, which a one-to-one assignment cannot express. Inside a group of overlapping visits one caregiver can take at most one, so one-to-one is exact there; groups are solved in time order, carrying bookings and added hours forward.

**Failure handling.** Max 8 agent steps; if the model ends without assigning or escalating, the visit is escalated automatically, so nothing is silently left uncovered. Every tool call is kept in an audit trail for the coordinator.

**Privacy.** The model gets IDs, not names; all strings going to the model pass through the redactor (names, phones, emails, SSN, Medicare IDs, DOB, street addresses). The redactor keeps a local mapping to restore names in the final message.

**Evals first.** Every change is measured on the same 300 scenarios: fill rate, rule-violation rate (must be 0), continuity, distance, cost and latency, plus agent coverage and escalation rate.
