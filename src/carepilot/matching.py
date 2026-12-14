"""Hard rules, soft scoring and three assignment strategies for open home-care visits.

Hard rules (a violation means the caregiver must not be sent):
  credential level, availability window, no double booking, weekly-hours cap,
  client language, client gender preference, pets, smoke-free homes.
Soft score (0-100, higher is better): continuity of care, travel distance, overtime cost, reliability.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import CARE_LEVELS, Caregiver, Client, Shift

OVERTIME_AFTER = 40.0
OVERTIME_MULTIPLIER = 1.5
WEIGHTS = {"continuity": 35, "distance": 30, "cost": 20, "reliability": 15}
MAX_REASONABLE_MILES = 25.0


def miles(lat1, lon1, lat2, lon2) -> float:
    """Great-circle distance (haversine) in miles."""
    r = 3958.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp, dl = p2 - p1, math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def violations(cg: Caregiver, client: Client, shift: Shift, booked: dict[str, list[Shift]] | None = None,
               extra_hours: float = 0.0) -> list[str]:
    """Every hard rule the caregiver would break by taking this visit (empty list = allowed)."""
    v = []
    if cg.id == shift.original_caregiver:
        v.append("is the caregiver who called off")
    if cg.level < CARE_LEVELS[client.required_level]:
        v.append(f"credential {cg.credential} below required {client.required_level}")
    win = cg.availability.get(shift.weekday)
    if not win or shift.start_hour < win[0] or shift.end_hour > win[1]:
        v.append("not available in this window")
    for other in (booked or {}).get(cg.id, []):
        if other.weekday == shift.weekday and other.start_hour < shift.end_hour and shift.start_hour < other.end_hour:
            v.append(f"double-booked with {other.id}")
    if cg.scheduled_hours + extra_hours + shift.hours > cg.max_weekly_hours + 8:  # agency allows up to 8 h overtime
        v.append("would exceed weekly hours cap")
    if client.language not in cg.languages:
        v.append(f"does not speak {client.language}")
    if client.gender_preference and cg.gender != client.gender_preference:
        v.append("client gender preference")
    if client.has_pets and not cg.ok_with_pets:
        v.append("not comfortable with pets")
    if client.smoke_free_required and cg.smoker:
        v.append("smoke-free home")
    return v


@dataclass
class Candidate:
    caregiver_id: str
    score: float
    miles: float
    continuity: bool
    overtime_hours: float
    cost: float
    breakdown: dict


def score(cg: Caregiver, client: Client, shift: Shift, extra_hours: float = 0.0) -> Candidate:
    d = miles(cg.lat, cg.lon, client.lat, client.lon)
    after = cg.scheduled_hours + extra_hours + shift.hours
    ot = max(0.0, after - OVERTIME_AFTER) - max(0.0, cg.scheduled_hours + extra_hours - OVERTIME_AFTER)
    cost = (shift.hours - ot) * cg.hourly_rate + ot * cg.hourly_rate * OVERTIME_MULTIPLIER
    base_cost = shift.hours * cg.hourly_rate
    parts = {
        "continuity": 1.0 if cg.id in client.past_caregivers else 0.0,
        "distance": max(0.0, 1 - d / MAX_REASONABLE_MILES),
        "cost": 1.0 - min(1.0, (cost - base_cost) / base_cost * 2) if base_cost else 1.0,
        "reliability": cg.reliability,
    }
    total = sum(WEIGHTS[k] * v for k, v in parts.items())
    return Candidate(cg.id, round(total, 2), round(d, 1), bool(parts["continuity"]), ot, round(cost, 2),
                     {k: round(WEIGHTS[k] * v, 1) for k, v in parts.items()})


def rank(shift: Shift, client: Client, caregivers: dict[str, Caregiver], booked=None, top: int = 5) -> list[Candidate]:
    ok = [score(cg, client, shift) for cg in caregivers.values() if not violations(cg, client, shift, booked)]
    return sorted(ok, key=lambda c: (-c.score, c.miles))[:top]


# ---------------- strategies for a batch of open visits ----------------
def assign_nearest(shifts, clients, caregivers, booked) -> dict[str, str | None]:
    """Baseline a busy coordinator might use: closest caregiver who is free at that time (ignores other rules)."""
    taken: dict[str, list[Shift]] = {k: list(v) for k, v in booked.items()}
    out = {}
    for s in shifts:
        cl = clients[s.client_id]
        free = [cg for cg in caregivers.values() if cg.id != s.original_caregiver
                and not [x for x in violations(cg, cl, s, taken) if x.startswith(("not available", "double-booked"))]]
        best = min(free, key=lambda cg: miles(cg.lat, cg.lon, cl.lat, cl.lon), default=None)
        out[s.id] = best.id if best else None
        if best:
            taken.setdefault(best.id, []).append(s)
    return out


def assign_greedy(shifts, clients, caregivers, booked) -> dict[str, str | None]:
    """Fill visits one by one with the best-scoring caregiver who breaks no hard rule."""
    taken: dict[str, list[Shift]] = {k: list(v) for k, v in booked.items()}
    added: dict[str, float] = {}
    out = {}
    for s in sorted(shifts, key=lambda s: (s.weekday, s.start_hour)):
        cl = clients[s.client_id]
        cands = [score(cg, cl, s, added.get(cg.id, 0)) for cg in caregivers.values()
                 if not violations(cg, cl, s, taken, added.get(cg.id, 0))]
        best = max(cands, key=lambda c: c.score, default=None)
        out[s.id] = best.caregiver_id if best else None
        if best:
            taken.setdefault(best.caregiver_id, []).append(s)
            added[best.caregiver_id] = added.get(best.caregiver_id, 0) + s.hours
    return out


def assign_optimal(shifts, clients, caregivers, booked) -> dict[str, str | None]:
    """Maximise total score across all open visits at once (Hungarian algorithm on a visit x caregiver matrix).

    Visits that overlap in time can't share a caregiver; we solve per overlapping group so the one-to-one
    assignment is exact inside each group, then re-check every hard rule on the combined result.
    """
    cg_ids = list(caregivers)
    out: dict[str, str | None] = {}
    taken: dict[str, list[Shift]] = {k: list(v) for k, v in booked.items()}
    added: dict[str, float] = {}
    for group in _overlap_groups(shifts):
        big = 1e6
        m = np.full((len(group), len(cg_ids)), big)
        for i, s in enumerate(group):
            cl = clients[s.client_id]
            for j, cid in enumerate(cg_ids):
                cg = caregivers[cid]
                if not violations(cg, cl, s, taken, added.get(cid, 0)):
                    m[i, j] = -score(cg, cl, s, added.get(cid, 0)).score
        rows, cols = linear_sum_assignment(m)
        for i, j in zip(rows, cols):
            s = group[i]
            if m[i, j] >= big:
                out[s.id] = None
                continue
            cid = cg_ids[j]
            out[s.id] = cid
            taken.setdefault(cid, []).append(s)
            added[cid] = added.get(cid, 0) + s.hours
        for s in group:
            out.setdefault(s.id, None)
    return out


def _overlap_groups(shifts: list[Shift]) -> list[list[Shift]]:
    """Group visits whose time windows overlap on the same day (connected components)."""
    ordered = sorted(shifts, key=lambda s: (s.weekday, s.start_hour, s.end_hour))
    groups, cur, cur_end, cur_day = [], [], None, None
    for s in ordered:
        if cur and s.weekday == cur_day and s.start_hour < cur_end:
            cur.append(s)
            cur_end = max(cur_end, s.end_hour)
        else:
            if cur:
                groups.append(cur)
            cur, cur_end, cur_day = [s], s.end_hour, s.weekday
    if cur:
        groups.append(cur)
    return groups
