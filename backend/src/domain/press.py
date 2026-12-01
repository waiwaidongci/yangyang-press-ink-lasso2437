"""Two-press shared ink table: vocabulary, thresholds and strip invariants.

两台胶印机共用一份调墨表。试片（drawdown strip）一旦确定用途即全局不可复用：
进过任一机台拟合池的片，不能再进入任一台的盲验池；补录批次带来的同一张片
按相同键去重，保留首次登记的机台归属与首次确认的用途。
"""
from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


# The two presses that share one ink adjustment table.
PRESSES = ("press-a", "press-b")

# A handoff needs a non-trivial fit pool on every press and a complete blind set
# before the per-press holdout error is meaningful.
MIN_FIT_PER_PRESS = 5
MIN_BLIND_PER_PRESS = 3

# Original acceptance gate, kept identical for both presses.
HOLDOUT_MAE_LIMIT = 0.2


class Purpose(StrEnum):
    FIT = "fit"
    BLIND = "blind"


class StripStatus(StrEnum):
    AVAILABLE = "available"
    FIT_CLAIMED = "fit_claimed"
    BLIND_CLAIMED = "blind_claimed"


class ClaimOutcome(StrEnum):
    CLAIMED = "claimed"
    CONFLICT = "conflict"
    WAITING = "waiting"


@dataclass(frozen=True)
class Strip:
    """One drawdown strip.

    ``press_code`` is the owning press and never changes. ``density`` is the
    record that may arrive late; a blind strip can be claimed without it.
    """
    strip_id: str
    press_code: str
    batch: str
    viscosity_s: float
    humidity_pct: float
    ink_temp_c: float
    press_speed: float
    return_flow_ml: float
    mix_minutes: float
    density: float | None
    purpose: Purpose | None = None
    claim_seq: int | None = None

    @property
    def status(self) -> StripStatus:
        if self.purpose == Purpose.FIT:
            return StripStatus.FIT_CLAIMED
        if self.purpose == Purpose.BLIND:
            return StripStatus.BLIND_CLAIMED
        return StripStatus.AVAILABLE

    @property
    def has_density(self) -> bool:
        return self.density is not None


@dataclass(frozen=True)
class ClaimResult:
    outcome: ClaimOutcome
    strip: Strip | None
    """The strip that now carries the requested purpose, or the conflicting strip."""
    reason: str | None = None
    """Machine-readable explanation for ``conflict`` / ``waiting``."""

    @property
    def claimed(self) -> bool:
        return self.outcome == ClaimOutcome.CLAIMED


@dataclass(frozen=True)
class RegisterResult:
    strip: Strip
    inserted: bool
    """False when a backfilled batch re-registered the same strip."""
    backfilled: bool
    """True when the strip already existed and this call only completed its data."""


class RegistryError(Exception):
    """Base class for registry-level rule violations."""


class StripOwnershipConflict(RegistryError):
    """A backfilled batch assigns a known strip to a different press.

    The original machine keeps the strip; the conflicting record is rejected.
    """


class StripNotFound(RegistryError):
    pass


class StripRegistry(Protocol):
    """Storage contract. Implementations must make each claim atomic.

    A concurrent fit-pick and blind-pick of the same strip resolves by claim
    order: the first confirmed purpose wins, the loser either receives another
    eligible strip or a ``waiting`` result when none is left.
    """

    def register(self, strip: Strip) -> RegisterResult: ...

    def claim_fit(self, count: int) -> list[ClaimResult]: ...

    def claim_blind(self, press_code: str, count: int) -> list[ClaimResult]: ...

    def record_density(self, strip_id: str, density: float) -> Strip: ...

    def get(self, strip_id: str) -> Strip | None: ...

    def list_strips(
        self, press_code: str | None = None, purpose: Purpose | None = None,
        complete_only: bool = False,
    ) -> list[Strip]: ...


def require_press(press_code: str) -> str:
    if press_code not in PRESSES:
        raise ValueError(f"Unknown press {press_code!r}; expected one of {PRESSES}.")
    return press_code
