"""In-memory strip registry.

A single re-entrant lock makes every claim atomic, which mirrors the
``SELECT ... FOR UPDATE`` row lock used by the PostgreSQL registry. The first
confirmed purpose therefore wins even when fit-pick and blind-pick collide.
"""
import threading
from dataclasses import replace

from src.domain.press import (
    ClaimOutcome,
    ClaimResult,
    PRESSES,
    Purpose,
    RegisterResult,
    Strip,
    StripOwnershipConflict,
    StripRegistry,
    require_press,
)


class InMemoryStripRegistry:
    def __init__(self):
        self._strips: dict[str, Strip] = {}
        self._lock = threading.RLock()
        self._seq = 0

    # -- ingestion ---------------------------------------------------------
    def register(self, strip: Strip) -> RegisterResult:
        require_press(strip.press_code)
        with self._lock:
            existing = self._strips.get(strip.strip_id)
            if existing is None:
                self._strips[strip.strip_id] = strip
                return RegisterResult(strip=strip, inserted=True, backfilled=False)
            if existing.press_code != strip.press_code:
                # 盲样归原机：补录不得改写机台归属。
                raise StripOwnershipConflict(
                    f"Strip {strip.strip_id} already belongs to {existing.press_code}; "
                    f"backfill from {strip.press_code} is rejected."
                )
            backfilled = False
            merged = existing
            if existing.density is None and strip.density is not None:
                merged = replace(existing, density=strip.density)
                backfilled = True
            self._strips[strip.strip_id] = merged
            return RegisterResult(strip=merged, inserted=False, backfilled=backfilled)

    def record_density(self, strip_id: str, density: float) -> Strip:
        with self._lock:
            existing = self._strips.get(strip_id)
            if existing is None:
                raise KeyError(strip_id)
            if existing.density is None:
                existing = replace(existing, density=density)
                self._strips[strip_id] = existing
            return existing

    # -- atomic claims -----------------------------------------------------
    def claim_fit(self, count: int) -> list[ClaimResult]:
        """Reserve fit strips across both presses, never from a blind pool.

        Strips are taken round-robin per press so both presses feed the shared
        fit and neither press is drained before its own blind pool is picked.
        """
        if count <= 0:
            raise ValueError("Fit claim count must be positive.")
        results: list[ClaimResult] = []
        with self._lock:
            pools = {
                press: sorted(
                    (s for s in self._strips.values()
                     if s.press_code == press and s.purpose is None),
                    key=lambda s: s.strip_id,
                )
                for press in PRESSES
            }
            claimed_total = 0
            while claimed_total < count:
                progressed = False
                for press in PRESSES:
                    if claimed_total >= count:
                        break
                    if pools[press]:
                        strip = pools[press].pop(0)
                        claimed = self._confirm(strip, Purpose.FIT)
                        results.append(ClaimResult(outcome=ClaimOutcome.CLAIMED, strip=claimed))
                        claimed_total += 1
                        progressed = True
                if not progressed:
                    break
            for _ in range(count - claimed_total):
                results.append(ClaimResult(
                    outcome=ClaimOutcome.WAITING, strip=None,
                    reason="no_eligible_fit_strip",
                ))
        return results

    def claim_blind(self, press_code: str, count: int) -> list[ClaimResult]:
        """Reserve blind strips for one press.

        Fit-used strips are ineligible for either press; strips without a
        density record are still claimable and stay owned by this press while
        the late record is awaited.
        """
        require_press(press_code)
        if count <= 0:
            raise ValueError("Blind claim count must be positive.")
        results: list[ClaimResult] = []
        with self._lock:
            candidates = sorted(
                (s for s in self._strips.values()
                 if s.press_code == press_code and s.purpose is None),
                key=lambda s: s.strip_id,
            )
            for strip in candidates[:count]:
                claimed = self._confirm(strip, Purpose.BLIND)
                results.append(ClaimResult(outcome=ClaimOutcome.CLAIMED, strip=claimed))
            for _ in range(max(0, count - len(candidates))):
                results.append(ClaimResult(
                    outcome=ClaimOutcome.WAITING, strip=None,
                    reason="no_eligible_blind_strip",
                ))
        return results

    def _confirm(self, strip: Strip, purpose: Purpose) -> Strip:
        # Re-read under the lock: whoever confirms first keeps the purpose.
        current = self._strips[strip.strip_id]
        if current.purpose is not None:
            raise RuntimeError(f"Strip {strip.strip_id} was claimed concurrently as {current.purpose}.")
        self._seq += 1
        claimed = replace(current, purpose=purpose, claim_seq=self._seq)
        self._strips[strip.strip_id] = claimed
        return claimed

    # -- reads -------------------------------------------------------------
    def get(self, strip_id: str) -> Strip | None:
        with self._lock:
            return self._strips.get(strip_id)

    def list_strips(
        self, press_code: str | None = None, purpose: Purpose | None = None,
        complete_only: bool = False,
    ) -> list[Strip]:
        with self._lock:
            items = list(self._strips.values())
        if press_code is not None:
            require_press(press_code)
            items = [s for s in items if s.press_code == press_code]
        if purpose is not None:
            items = [s for s in items if s.purpose == purpose]
        if complete_only:
            items = [s for s in items if s.has_density]
        return sorted(items, key=lambda s: (s.press_code, s.strip_id))

    def per_press_counts(self) -> dict[str, dict[str, int]]:
        summary = {press: {"fit": 0, "blind": 0, "blind_complete": 0, "available": 0}
                   for press in PRESSES}
        for strip in self._strips.values():
            bucket = summary[strip.press_code]
            if strip.purpose == Purpose.FIT:
                bucket["fit"] += 1
            elif strip.purpose == Purpose.BLIND:
                bucket["blind"] += 1
                if strip.has_density:
                    bucket["blind_complete"] += 1
            else:
                bucket["available"] += 1
        return summary
