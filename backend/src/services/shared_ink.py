"""Application workflow for the two-press shared ink adjustment table.

All cross-entity rules live here so the HTTP layer stays thin:
- registration/dedup of backfilled batches and immutable press ownership;
- atomic first-confirmed-purpose-wins claims with wait/conflict handling;
- one shared fit, per-press blind validation, both-press handoff gate.
"""
from src.domain import handoff_shared, shared
from src.domain.press import (
    ClaimOutcome,
    ClaimResult,
    MIN_BLIND_PER_PRESS,
    PRESSES,
    Purpose,
    Strip,
    StripOwnershipConflict,
    StripRegistry,
    require_press,
)


class SharedInkService:
    def __init__(self, registry: StripRegistry):
        self.registry = registry

    # -- ingestion ---------------------------------------------------------
    def ingest_batch(self, batch: str, rows: list[Strip]) -> dict:
        accepted, duplicates, conflicts = [], [], []
        for strip in rows:
            try:
                result = self.registry.register(strip)
            except StripOwnershipConflict as error:
                conflicts.append({"strip_id": strip.strip_id, "reason": str(error)})
                continue
            target = duplicates if result.backfilled or not result.inserted else accepted
            target.append({
                "strip_id": result.strip.strip_id,
                "press_code": result.strip.press_code,
                "status": result.strip.status.value,
                "density_present": result.strip.has_density,
            })
        return {"batch": batch, "accepted": accepted,
                "duplicates": duplicates, "ownership_conflicts": conflicts}

    def record_density(self, strip_id: str, density: float) -> dict:
        strip = self.registry.record_density(strip_id, density)
        return {"strip_id": strip.strip_id, "press_code": strip.press_code,
                "purpose": strip.purpose.value if strip.purpose else None,
                "density_present": strip.has_density}

    # -- claims ------------------------------------------------------------
    def pick_fit_strips(self, count: int) -> dict:
        results = self.registry.claim_fit(count)
        return self._claim_payload("fit", results)

    def pick_blind_strips(self, press_code: str, count: int) -> dict:
        require_press(press_code)
        results = self.registry.claim_blind(press_code, count)
        payload = self._claim_payload(f"blind:{press_code}", results)
        payload["press_code"] = press_code
        return payload

    def _claim_payload(self, kind: str, results: list[ClaimResult]) -> dict:
        claimed, waiting, conflicts = [], [], []
        for result in results:
            if result.outcome == ClaimOutcome.CLAIMED:
                claimed.append({
                    "strip_id": result.strip.strip_id,
                    "press_code": result.strip.press_code,
                    "purpose": result.strip.purpose.value,
                    "density_present": result.strip.has_density,
                })
            elif result.outcome == ClaimOutcome.WAITING:
                waiting.append({"reason": result.reason})
            else:
                conflicts.append({"strip_id": result.strip.strip_id, "reason": result.reason})
        return {
            "kind": kind,
            "claimed": claimed,
            "waiting": waiting,
            "conflicts": conflicts,
            # 没片就等：调用方收齐合格片后重试，而不是复用任何已占用片。
            "must_wait": bool(waiting) and not claimed,
        }

    # -- evaluation --------------------------------------------------------
    def evaluate(self, alpha: float) -> dict:
        fit_strips = self.registry.list_strips(purpose=Purpose.FIT, complete_only=True)
        model = shared.fit_shared(fit_strips, alpha)
        all_strips = self.registry.list_strips()
        evaluation = shared.evaluate_presses(model, all_strips)
        gate = handoff_shared.handoff(evaluation)
        return {
            "retained_channels": model.retained,
            "fit_count": model.fit_count,
            "fit_per_press": model.fit_per_press,
            "alpha": alpha,
            "min_blind_per_press": MIN_BLIND_PER_PRESS,
            "presses": evaluation["per_press"],
            "handoff": gate,
        }

    def press_summary(self) -> dict:
        summary = self.registry.per_press_counts()
        for press in PRESSES:
            summary[press]["min_blind_complete"] = MIN_BLIND_PER_PRESS
        return {"presses": PRESSES, "counts": summary}
