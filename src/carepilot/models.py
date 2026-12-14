"""Domain objects for a US home-care agency: caregivers, clients and visits (shifts)."""
from __future__ import annotations

from dataclasses import dataclass, field

# Credential ladder: a caregiver can cover any visit that needs their level or lower.
CARE_LEVELS = {"Companion": 0, "HHA": 1, "CNA": 2, "LPN": 3}


@dataclass(frozen=True)
class Caregiver:
    id: str
    name: str
    credential: str                 # Companion | HHA | CNA | LPN
    languages: frozenset[str]
    gender: str                     # F | M
    lat: float
    lon: float
    ok_with_pets: bool
    smoker: bool
    availability: dict[int, tuple[int, int]]  # weekday -> (start_hour, end_hour)
    scheduled_hours: float          # hours already booked this week
    hourly_rate: float
    reliability: float              # share of past shifts worked as booked (0-1)
    max_weekly_hours: float = 40.0

    @property
    def level(self) -> int:
        return CARE_LEVELS[self.credential]


@dataclass(frozen=True)
class Client:
    id: str
    name: str
    address: str
    phone: str
    lat: float
    lon: float
    required_level: str
    language: str
    gender_preference: str | None   # F | M | None
    has_pets: bool
    smoke_free_required: bool
    past_caregivers: frozenset[str] = field(default_factory=frozenset)  # continuity of care


@dataclass(frozen=True)
class Shift:
    id: str
    client_id: str
    weekday: int                    # 0 = Monday
    start_hour: int
    end_hour: int
    original_caregiver: str | None = None

    @property
    def hours(self) -> int:
        return self.end_hour - self.start_hour
