"""Call-off recovery agent: a tool-calling loop that covers an open visit or escalates it to a human.

The agent can only act through the tools below. Every tool call is recorded in an audit trail, hard rules are
re-checked inside `assign_shift` (the model cannot assign a caregiver who breaks a rule, whatever it says),
and every text sent to an LLM goes through the PHI redactor first.

Two "brains" drive the same loop:
  * RulePolicy       - deterministic, no API key needed (used in tests, CI and evals)
  * ClaudePolicy     - Anthropic Messages API with tool use, enabled when ANTHROPIC_API_KEY is set
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

from . import matching
from .models import Caregiver, Client, Shift
from .privacy import Redactor

MAX_STEPS = 8
MIN_SCORE_TO_AUTO_ASSIGN = 45.0


@dataclass
class Agency:
    caregivers: dict[str, Caregiver]
    clients: dict[str, Client]
    shifts: dict[str, Shift]
    booked: dict[str, list[Shift]]
    outbox: list[dict] = field(default_factory=list)
    assignments: dict[str, str] = field(default_factory=dict)
    escalations: list[dict] = field(default_factory=list)


# ---------------------------------------------------------------- tools
TOOL_SPECS = [
    {"name": "get_shift", "description": "Get the open visit: client care needs, time window, and who called off.",
     "input_schema": {"type": "object", "properties": {"shift_id": {"type": "string"}}, "required": ["shift_id"]}},
    {"name": "find_candidates", "description": "Ranked caregivers who break no hard rule for this visit, with score breakdown.",
     "input_schema": {"type": "object", "properties": {"shift_id": {"type": "string"}, "top": {"type": "integer"}}, "required": ["shift_id"]}},
    {"name": "check_rules", "description": "List the hard rules a specific caregiver would break for this visit.",
     "input_schema": {"type": "object", "properties": {"shift_id": {"type": "string"}, "caregiver_id": {"type": "string"}},
                      "required": ["shift_id", "caregiver_id"]}},
    {"name": "draft_sms", "description": "Queue an SMS offer to a caregiver (sent only after the visit is assigned).",
     "input_schema": {"type": "object", "properties": {"caregiver_id": {"type": "string"}, "text": {"type": "string"}},
                      "required": ["caregiver_id", "text"]}},
    {"name": "assign_shift", "description": "Assign the caregiver to the visit. Fails if any hard rule is broken.",
     "input_schema": {"type": "object", "properties": {"shift_id": {"type": "string"}, "caregiver_id": {"type": "string"}},
                      "required": ["shift_id", "caregiver_id"]}},
    {"name": "escalate", "description": "Hand the visit to a human coordinator with a short reason.",
     "input_schema": {"type": "object", "properties": {"shift_id": {"type": "string"}, "reason": {"type": "string"}},
                      "required": ["shift_id", "reason"]}},
]


class Tools:
    def __init__(self, agency: Agency):
        self.a = agency

    def get_shift(self, shift_id):
        s = self.a.shifts[shift_id]
        c = self.a.clients[s.client_id]
        return {"shift_id": s.id, "client_id": c.id, "weekday": s.weekday, "start_hour": s.start_hour, "end_hour": s.end_hour,
                "required_level": c.required_level, "language": c.language, "gender_preference": c.gender_preference,
                "has_pets": c.has_pets, "smoke_free_required": c.smoke_free_required, "called_off": s.original_caregiver}

    def find_candidates(self, shift_id, top=5):
        s = self.a.shifts[shift_id]
        ranked = matching.rank(s, self.a.clients[s.client_id], self.a.caregivers, self.a.booked, top=top)
        return [{"caregiver_id": r.caregiver_id, "score": r.score, "miles": r.miles, "knows_client": r.continuity,
                 "overtime_hours": r.overtime_hours, "breakdown": r.breakdown} for r in ranked]

    def check_rules(self, shift_id, caregiver_id):
        s = self.a.shifts[shift_id]
        return {"violations": matching.violations(self.a.caregivers[caregiver_id], self.a.clients[s.client_id], s, self.a.booked)}

    def draft_sms(self, caregiver_id, text):
        if len(text) > 320:
            return {"ok": False, "error": "SMS longer than 320 characters"}
        self.a.outbox.append({"to": caregiver_id, "text": text})
        return {"ok": True}

    def assign_shift(self, shift_id, caregiver_id):
        s = self.a.shifts[shift_id]
        v = matching.violations(self.a.caregivers[caregiver_id], self.a.clients[s.client_id], s, self.a.booked)
        if v:
            return {"ok": False, "violations": v}  # guardrail: the model cannot override hard rules
        self.a.assignments[shift_id] = caregiver_id
        self.a.booked.setdefault(caregiver_id, []).append(s)
        return {"ok": True}

    def escalate(self, shift_id, reason):
        self.a.escalations.append({"shift_id": shift_id, "reason": reason})
        return {"ok": True}

    def call(self, name, args):
        return getattr(self, name)(**args)


# ---------------------------------------------------------------- policies
class RulePolicy:
    """Deterministic policy: look -> rank -> offer the best -> assign, or escalate."""

    def run(self, shift_id: str, tools: Tools, trace: list) -> str:
        def step(name, **args):
            out = tools.call(name, args)
            trace.append({"tool": name, "input": args, "output": out})
            return out

        shift = step("get_shift", shift_id=shift_id)
        cands = step("find_candidates", shift_id=shift_id, top=5)
        if not cands:
            step("escalate", shift_id=shift_id, reason="No caregiver meets every hard rule for this visit")
            return "escalated"
        best = cands[0]
        if best["score"] < MIN_SCORE_TO_AUTO_ASSIGN:
            step("escalate", shift_id=shift_id, reason=f"Best match scores only {best['score']}; coordinator should decide")
            return "escalated"
        day = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][shift["weekday"]]
        step("draft_sms", caregiver_id=best["caregiver_id"],
             text=f"Hi, an open visit needs cover {day} {shift['start_hour']}:00-{shift['end_hour']}:00, about {best['miles']} miles "
                  f"from you. Reply YES to accept. Thank you!")
        res = step("assign_shift", shift_id=shift_id, caregiver_id=best["caregiver_id"])
        return "assigned" if res["ok"] else "failed"


class ClaudePolicy:
    """LLM policy using the Anthropic Messages API with tool use. The model sees only redacted data."""

    def __init__(self, model: str | None = None, api_key: str | None = None, transport=None):
        self.model = model or os.environ.get("CAREPILOT_MODEL", "claude-sonnet-5-5")
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY", "")
        self.transport = transport or self._http  # injectable for tests

    def _http(self, payload: dict) -> dict:
        import requests
        r = requests.post("https://api.anthropic.com/v1/messages", timeout=60, json=payload,
                          headers={"x-api-key": self.api_key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        r.raise_for_status()
        return r.json()

    def run(self, shift_id: str, tools: Tools, trace: list) -> str:
        names = {c.name: c.id for c in tools.a.clients.values()}
        red = Redactor({n: f"CLIENT_{cid}" for n, cid in names.items()})
        system = ("You are a home-care scheduling assistant. A caregiver called off a visit. Use the tools to cover it with the "
                  "best caregiver who breaks no hard rule, send them a short friendly SMS offer, then assign. If nobody fits or the "
                  "best score is below 45, escalate to a coordinator. Never invent caregiver IDs.")
        messages = [{"role": "user", "content": red.redact(f"Cover open visit {shift_id}.")}]
        outcome = "incomplete"
        for _ in range(MAX_STEPS):
            resp = self.transport({"model": self.model, "max_tokens": 1024, "system": system, "tools": TOOL_SPECS, "messages": messages})
            messages.append({"role": "assistant", "content": resp["content"]})
            uses = [b for b in resp["content"] if b.get("type") == "tool_use"]
            if not uses:
                break
            results = []
            for u in uses:
                out = tools.call(u["name"], u["input"])
                trace.append({"tool": u["name"], "input": u["input"], "output": out})
                if u["name"] == "assign_shift" and out.get("ok"):
                    outcome = "assigned"
                if u["name"] == "escalate":
                    outcome = "escalated"
                results.append({"type": "tool_result", "tool_use_id": u["id"], "content": red.redact(json.dumps(out))})
            messages.append({"role": "user", "content": results})
            if outcome in {"assigned", "escalated"}:
                break
        return outcome


def recover(agency: Agency, shift_id: str, policy=None) -> dict:
    policy = policy or (ClaudePolicy() if os.environ.get("ANTHROPIC_API_KEY") else RulePolicy())
    trace: list = []
    outcome = policy.run(shift_id, Tools(agency), trace)
    if outcome not in {"assigned", "escalated"}:  # safety net: never leave a visit silently uncovered
        Tools(agency).escalate(shift_id, f"Agent finished without a decision ({outcome})")
        outcome = "escalated"
    return {"shift_id": shift_id, "outcome": outcome, "caregiver_id": agency.assignments.get(shift_id), "trace": trace}
