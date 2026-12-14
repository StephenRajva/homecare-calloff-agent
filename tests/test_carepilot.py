import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from carepilot import agent, intake, matching, synthetic  # noqa: E402
from carepilot.models import Caregiver, Client, Shift  # noqa: E402
from carepilot.privacy import Redactor  # noqa: E402

ALL_WEEK = {d: (6, 22) for d in range(7)}


def cg(id, **kw):
    base = dict(id=id, name=f"N {id}", credential="HHA", languages=frozenset({"English"}), gender="F", lat=32.78, lon=-96.80,
                ok_with_pets=True, smoker=False, availability=ALL_WEEK, scheduled_hours=20, hourly_rate=18, reliability=0.95)
    base.update(kw)
    return Caregiver(**base)


def cl(**kw):
    base = dict(id="CL1", name="Margaret Ellis", address="12 Oak St", phone="(214) 555-1234", lat=32.78, lon=-96.80,
                required_level="HHA", language="English", gender_preference=None, has_pets=False, smoke_free_required=False)
    base.update(kw)
    return Client(**base)


SHIFT = Shift("S1", "CL1", 1, 9, 13, "CGX")


@pytest.mark.parametrize("caregiver,client,reason", [
    (cg("A", credential="Companion"), cl(), "credential"),
    (cg("A", availability={1: (12, 20)}), cl(), "not available"),
    (cg("A", languages=frozenset({"English"})), cl(language="Spanish"), "does not speak"),
    (cg("A", gender="M"), cl(gender_preference="F"), "gender"),
    (cg("A", ok_with_pets=False), cl(has_pets=True), "pets"),
    (cg("A", smoker=True), cl(smoke_free_required=True), "smoke-free"),
    (cg("A", scheduled_hours=46), cl(), "weekly hours"),
    (cg("CGX"), cl(), "called off"),
])
def test_each_hard_rule(caregiver, client, reason):
    assert any(reason in v for v in matching.violations(caregiver, client, SHIFT))


def test_double_booking_detected():
    booked = {"A": [Shift("B1", "x", 1, 12, 14)]}
    assert any("double-booked" in v for v in matching.violations(cg("A"), cl(), SHIFT, booked))
    assert not matching.violations(cg("A"), cl(), SHIFT, {"A": [Shift("B2", "x", 1, 13, 15)]})  # back-to-back is fine


def test_continuity_and_distance_drive_ranking():
    near_new, far_known = cg("A"), cg("B", lat=32.86)
    client = cl(past_caregivers=frozenset({"B"}))
    r = matching.rank(SHIFT, client, {"A": near_new, "B": far_known})
    assert r[0].caregiver_id == "B" and r[0].continuity


def test_overtime_cost():
    c = matching.score(cg("A", scheduled_hours=38, hourly_rate=20), cl(), SHIFT)
    assert c.overtime_hours == 2 and c.cost == 2 * 20 + 2 * 20 * 1.5


def test_hungarian_beats_greedy_when_visits_compete():
    # greedy gives the only Spanish speaker to the first visit; the optimiser saves her for the visit that needs her
    caregivers = {"SP": cg("SP", languages=frozenset({"English", "Spanish"})), "EN": cg("EN", lat=32.80)}
    clients = {"C1": cl(id="C1", past_caregivers=frozenset({"SP"})), "C2": cl(id="C2", language="Spanish")}
    shifts = [Shift("V1", "C1", 1, 9, 12), Shift("V2", "C2", 1, 9, 12)]
    g = matching.assign_greedy(shifts, clients, caregivers, {})
    o = matching.assign_optimal(shifts, clients, caregivers, {})
    assert sum(v is not None for v in g.values()) == 1
    assert o == {"V1": "EN", "V2": "SP"}


def test_redactor_removes_phi_and_restores():
    r = Redactor({"Margaret Ellis": "CLIENT_1"})
    text = "Margaret Ellis (DOB 04/12/1941) lives at 1200 Maple Ave, phone (214) 555-0199, SSN 123-45-6789. Margaret prefers mornings."
    red = r.redact(text)
    for leak in ("Margaret", "1941", "Maple", "555-0199", "123-45-6789"):
        assert leak not in red
    assert red.count("CLIENT_1") == 2
    assert r.restore("CLIENT_1 is covered") == "Margaret Ellis is covered"


def _agency(caregivers, client=None):
    client = client or cl()
    return agent.Agency(caregivers, {client.id: client}, {"S1": SHIFT}, {})


def test_agent_assigns_best_and_drafts_sms():
    a = _agency({"A": cg("A"), "B": cg("B", lat=33.0)})
    r = agent.recover(a, "S1", agent.RulePolicy())
    assert r["outcome"] == "assigned" and r["caregiver_id"] == "A"
    assert a.outbox and len(a.outbox[0]["text"]) <= 320
    assert [t["tool"] for t in r["trace"]] == ["get_shift", "find_candidates", "draft_sms", "assign_shift"]


def test_agent_escalates_when_nobody_fits():
    a = _agency({"A": cg("A", credential="Companion")})
    r = agent.recover(a, "S1", agent.RulePolicy())
    assert r["outcome"] == "escalated" and a.escalations


def test_assign_tool_refuses_rule_breaking_choice():
    a = _agency({"A": cg("A", smoker=True)}, cl(smoke_free_required=True))
    out = agent.Tools(a).assign_shift("S1", "A")
    assert out["ok"] is False and "S1" not in a.assignments


def test_claude_policy_tool_loop_with_recorded_responses():
    """Replays Anthropic Messages API responses (tool_use blocks) to test the loop without a network call."""
    a = _agency({"A": cg("A")})
    scripted = iter([
        {"content": [{"type": "tool_use", "id": "t1", "name": "find_candidates", "input": {"shift_id": "S1"}}], "stop_reason": "tool_use"},
        {"content": [{"type": "text", "text": "Offering to A."},
                     {"type": "tool_use", "id": "t2", "name": "draft_sms", "input": {"caregiver_id": "A", "text": "Open visit Tue 9-13, reply YES"}},
                     {"type": "tool_use", "id": "t3", "name": "assign_shift", "input": {"shift_id": "S1", "caregiver_id": "A"}}], "stop_reason": "tool_use"},
    ])
    seen = []

    def transport(payload):
        seen.append(payload)
        return next(scripted)

    r = agent.recover(a, "S1", agent.ClaudePolicy(api_key="test", transport=transport))
    assert r["outcome"] == "assigned" and a.assignments["S1"] == "A"
    assert seen[0]["tools"][0]["name"] == "get_shift"
    assert all("Margaret" not in str(p["messages"]) for p in seen)  # no client name reaches the model


def test_claude_policy_that_never_decides_is_escalated():
    a = _agency({"A": cg("A")})
    r = agent.recover(a, "S1", agent.ClaudePolicy(api_key="t", transport=lambda p: {"content": [{"type": "text", "text": "Hmm."}]}))
    assert r["outcome"] == "escalated"


@pytest.mark.parametrize("note,field,value", [
    ("Needs Hoyer lift transfers", "required_level", "CNA"),
    ("Insulin injections daily", "required_level", "LPN"),
    ("No pets in the home", "has_pets", False),
    ("Has two cats", "has_pets", True),
    ("Client does not speak Spanish", "language", "English"),
    ("Gentleman caregiver requested", "gender_preference", "M"),
    ("Uses oxygen at night", "smoke_free_required", True),
    ("6 hours per day", "hours_per_visit", 6),
])
def test_intake_extraction(note, field, value):
    assert intake.extract(note)[field] == value


def test_evals_run_and_hold_invariants():
    sys.path.insert(0, str(ROOT / "evals"))
    import run_evals
    res = run_evals.main()
    st = res["strategies"]
    assert st["Greedy best score"]["rule_violation_pct"] == 0 and st["Optimal batch (Hungarian)"]["rule_violation_pct"] == 0
    assert st["Optimal batch (Hungarian)"]["fill_rate_pct"] >= st["Greedy best score"]["fill_rate_pct"]
    assert res["agent"]["rule_violations"] == 0
