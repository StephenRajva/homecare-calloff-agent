"""Cover one call-off end to end and print the agent's audit trail.
Uses Claude if ANTHROPIC_API_KEY is set, otherwise the deterministic rule policy."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from carepilot import agent, synthetic  # noqa: E402

ag = synthetic.build()
ag.booked = synthetic.base_bookings(ag)
shift = synthetic.calloff_scenarios(ag, n=1)[0][0]
ag.shifts = {shift.id: shift}
result = agent.recover(ag, shift.id)
print(f"Visit {shift.id} for client {shift.client_id} ({shift.start_hour}:00-{shift.end_hour}:00), called off by {shift.original_caregiver}")
for i, step in enumerate(result["trace"], 1):
    out = json.dumps(step["output"])
    print(f"{i}. {step['tool']}({json.dumps(step['input'])}) -> {out[:180]}{'...' if len(out) > 180 else ''}")
print(f"Outcome: {result['outcome']} -> {result['caregiver_id']}")
if ag.outbox:
    print(f"SMS: {ag.outbox[0]['text']}")
