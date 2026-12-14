"""Synthetic agency: caregivers, clients, a week of booked visits and call-off scenarios (fixed seeds).
Names are generated from common first/last names; addresses and phones are fake (555 numbers)."""
from __future__ import annotations

import numpy as np

from .agent import Agency
from .models import Caregiver, Client, Shift

FIRST = ["Maria", "James", "Linda", "Robert", "Patricia", "Carlos", "Jennifer", "Michael", "Rosa", "David", "Mary", "Jose",
         "Elizabeth", "Anh", "Susan", "Miguel", "Karen", "Daniel", "Lucia", "Grace", "Thomas", "Ana", "Joseph", "Ngoc"]
LAST = ["Garcia", "Smith", "Johnson", "Nguyen", "Martinez", "Brown", "Lopez", "Davis", "Hernandez", "Wilson", "Tran", "Moore"]
STREETS = ["Oak", "Maple", "Cedar", "Elm", "Pine", "Lake", "Hill", "Park"]
CENTER = (32.78, -96.80)  # a fictional agency serving a metro area around Dallas, TX


def build(n_caregivers=90, n_clients=110, seed=3) -> Agency:
    rng = np.random.default_rng(seed)
    cgs, cls_ = {}, {}
    for i in range(n_caregivers):
        langs = {"English"} | ({"Spanish"} if rng.random() < 0.4 else set()) | ({"Vietnamese"} if rng.random() < 0.08 else set())
        avail = {}
        for d in range(7):
            if rng.random() < (0.8 if d < 5 else 0.45):
                s = int(rng.choice([6, 7, 8, 12, 14]))
                avail[d] = (s, min(22, s + int(rng.choice([8, 10, 12]))))
        cid = f"CG{i + 1:03d}"
        cgs[cid] = Caregiver(cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}", str(rng.choice(["Companion", "HHA", "CNA", "LPN"], p=[.15, .45, .3, .1])),
                             frozenset(langs), str(rng.choice(["F", "M"], p=[.85, .15])),
                             CENTER[0] + rng.normal(0, .12), CENTER[1] + rng.normal(0, .15), bool(rng.random() < .75),
                             bool(rng.random() < .12), avail, float(rng.integers(8, 38)), float(rng.choice([15, 16, 17, 18, 20, 24])),
                             float(np.clip(rng.normal(.93, .05), .7, 1)))
    ids = list(cgs)
    for i in range(n_clients):
        lang = str(rng.choice(["English", "Spanish", "Vietnamese"], p=[.68, .27, .05]))
        cid = f"CL{i + 1:03d}"
        cls_[cid] = Client(cid, f"{rng.choice(FIRST)} {rng.choice(LAST)}",
                           f"{int(rng.integers(100, 9999))} {rng.choice(STREETS)} St", f"(214) 555-{int(rng.integers(1000, 9999))}",
                           CENTER[0] + rng.normal(0, .12), CENTER[1] + rng.normal(0, .15),
                           str(rng.choice(["Companion", "HHA", "CNA", "LPN"], p=[.2, .5, .25, .05])), lang,
                           str(rng.choice(["F", "M"])) if rng.random() < .3 else None, bool(rng.random() < .35), bool(rng.random() < .4),
                           frozenset(rng.choice(ids, size=int(rng.integers(1, 4)), replace=False)))
    return Agency(cgs, cls_, {}, {})


def calloff_scenarios(agency: Agency, n=300, batch_max=8, seed=11) -> list[list[Shift]]:
    """Each scenario: 1-8 visits on the same morning lose their caregivers at short notice (e.g. a storm or flu week),
    so the visits compete for the same available caregivers."""
    rng = np.random.default_rng(seed)
    clients, cg_ids = list(agency.clients), list(agency.caregivers)
    out = []
    for k in range(n):
        day = int(rng.integers(0, 7))
        batch = []
        for j in range(int(rng.integers(1, batch_max + 1))):
            start = int(rng.choice([7, 8, 9]))
            batch.append(Shift(f"S{k:03d}-{j}", str(rng.choice(clients)), day, start, start + int(rng.choice([2, 3, 4, 6])),
                               str(rng.choice(cg_ids))))
        out.append(batch)
    return out


def base_bookings(agency: Agency, seed=5) -> dict[str, list[Shift]]:
    """Visits caregivers are already booked on this week (used for double-booking checks)."""
    rng = np.random.default_rng(seed)
    booked: dict[str, list[Shift]] = {}
    k = 0
    for cg in agency.caregivers.values():
        for d, (a, b) in cg.availability.items():
            if rng.random() < 0.5 and b - a >= 4:
                s = int(rng.integers(a, b - 2))
                booked.setdefault(cg.id, []).append(Shift(f"B{k:04d}", "existing", d, s, s + 2))
                k += 1
    return booked
