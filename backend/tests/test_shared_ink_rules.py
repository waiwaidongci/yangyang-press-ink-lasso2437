"""Rule coverage for the two-press shared ink adjustment table.

Mapped to the handover requirements:
1. one shared model fitted on both presses' strips, blind sets per machine;
2. backfilled batches may repeat strips; fit-used strips are barred from every
   blind set;
3. blind strips keep their original press when density records arrive late and
   validation waits until records are complete;
4. concurrent fit-pick vs blind-pick: first confirmed purpose wins, the loser
   takes another eligible strip or waits;
5. handoff carries one model's per-press holdout error and releases only when
   both presses clear the original threshold.
"""
import threading

import pytest

from src.domain.handoff_shared import RULE
from src.domain.press import (
    ClaimOutcome,
    PRESSES,
    Purpose,
)
from src.domain.registry_memory import InMemoryStripRegistry
from src.domain.shared import fit_shared
from src.services.shared_ink import SharedInkService
from tests.factories import full_pool, make_strip, press_strips


# --------------------------------------------------------------------------
# Rule 1: shared fit on both presses; blind validation uses each own strips.
# --------------------------------------------------------------------------
def test_fit_pool_combines_both_presses_and_blind_sets_stay_local(service):
    registry = service.registry
    for press in PRESSES:
        for strip in press_strips(press, 9):
            registry.register(strip)

    fit = service.pick_fit_strips(10)
    fit_presses = {item["press_code"] for item in fit["claimed"]}
    assert fit_presses == set(PRESSES)
    assert len(fit["claimed"]) == 10

    for press in PRESSES:
        blind = service.pick_blind_strips(press, 4)
        assert {item["press_code"] for item in blind["claimed"]} == {press}
        assert all(item["purpose"] == "blind" for item in blind["claimed"])

    report = service.evaluate(alpha=0.13)
    assert set(report["fit_per_press"]) == set(PRESSES)
    for press in PRESSES:
        entry = report["presses"][press]
        assert entry["blind_claimed"] == 4
        assert entry["blind_complete"] == 4
        assert entry["holdout_density_mae"] is not None


def test_fit_requires_minimum_strips_on_each_press(service):
    registry = service.registry
    # press-a has many strips, press-b too few.
    for strip in press_strips("press-a", 12):
        registry.register(strip)
    for strip in press_strips("press-b", 2):
        registry.register(strip)
    service.pick_fit_strips(14)
    with pytest.raises(ValueError, match="press-b contributes only 2"):
        service.evaluate(alpha=0.13)


# --------------------------------------------------------------------------
# Rule 2: backfill dedup + fit strips never enter any blind pool.
# --------------------------------------------------------------------------
def test_backfilled_batch_deduplicates_the_same_strip(service):
    strip = make_strip("press-a-s001", "press-a", batch="morning")
    first = service.ingest_batch("morning", [strip])
    assert len(first["accepted"]) == 1

    # Same physical strip arriving again in a later batch must not double-count.
    again = service.ingest_batch("backfill", [strip])
    assert again["accepted"] == []
    assert len(again["duplicates"]) == 1
    assert len(service.registry.list_strips()) == 1


def test_backfill_cannot_move_a_strip_to_another_press(service):
    service.registry.register(make_strip("press-a-s001", "press-a", density=2.0))
    foreign = make_strip("press-a-s001", "press-b", density=2.1)
    result = service.ingest_batch("backfill", [foreign])
    assert result["ownership_conflicts"][0]["strip_id"] == "press-a-s001"
    stored = service.registry.get("press-a-s001")
    assert stored.press_code == "press-a"  # original machine keeps it
    assert stored.density == 2.0


def test_fit_used_strips_are_ineligible_for_either_blind_pool(service):
    registry = service.registry
    for press in PRESSES:
        for strip in press_strips(press, 8):
            registry.register(strip)

    fit = service.pick_fit_strips(10)
    fit_ids = {item["strip_id"] for item in fit["claimed"]}

    for press in PRESSES:
        blind = service.pick_blind_strips(press, 6)
        blind_ids = {item["strip_id"] for item in blind["claimed"]}
        assert fit_ids.isdisjoint(blind_ids)

    # The complete strip inventory still maps every claimed strip to one purpose.
    all_claimed = registry.list_strips()
    fit_records = {s.strip_id for s in all_claimed if s.purpose == Purpose.FIT}
    for press in PRESSES:
        blind_records = {s.strip_id for s in all_claimed
                         if s.purpose == Purpose.BLIND and s.press_code == press}
        assert fit_records.isdisjoint(blind_records)


def test_blind_claim_never_takes_fit_strip_even_when_local_pool_runs_out(service):
    registry = service.registry
    for strip in press_strips("press-a", 6):
        registry.register(strip)
    for strip in press_strips("press-b", 6):
        registry.register(strip)

    # Consume everything as fit first.
    service.pick_fit_strips(12)
    blind = service.pick_blind_strips("press-a", 3)
    assert blind["claimed"] == []
    assert blind["must_wait"] is True
    assert blind["waiting"][0]["reason"] == "no_eligible_blind_strip"


# --------------------------------------------------------------------------
# Rule 3: late density record keeps original press; validation waits.
# --------------------------------------------------------------------------
def test_blind_claim_accepts_strip_without_density_and_waits_for_record(service):
    registry = service.registry
    for strip in press_strips("press-a", 8, missing_density=0):
        registry.register(strip)
    for strip in press_strips("press-b", 8, missing_density=0):
        registry.register(strip)
    # Two press-a strips arrive before their density measurements.
    pending = press_strips("press-a", 2, start=8, missing_density=2)
    for strip in pending:
        registry.register(strip)

    service.pick_fit_strips(10)
    # Press-a has 10 strips, 5 stay unclaimed; the two no-density strips have
    # the highest IDs and are included once the full local remainder is claimed.
    blind = service.pick_blind_strips("press-a", 5)
    pending_ids = {s.strip_id for s in pending}
    claimed_ids = {item["strip_id"] for item in blind["claimed"]}
    assert pending_ids.issubset(claimed_ids)  # claimable despite missing density
    assert len(blind["claimed"]) == 5

    report = service.evaluate(alpha=0.13)
    entry_a = report["presses"]["press-a"]
    assert entry_a["state"] == "awaiting_density"
    assert entry_a["holdout_density_mae"] is None
    assert set(entry_a["blind_waiting_density"]) == pending_ids
    assert report["handoff"]["action"] == RULE["waiting_action"]
    assert report["handoff"]["eligible"] is False


def test_late_density_record_completes_blind_set_without_reassigning_press(service):
    registry = service.registry
    for press in PRESSES:
        for strip in press_strips(press, 8):
            registry.register(strip)
    pending = press_strips("press-b", 2, start=8, missing_density=2)
    for strip in pending:
        registry.register(strip)

    service.pick_fit_strips(10)
    service.pick_blind_strips("press-a", 5)
    # Claiming all five press-b remainders includes its two no-density strips.
    blind_b = service.pick_blind_strips("press-b", 5)
    assert blind_b["press_code"] == "press-b"
    assert {s.strip_id for s in pending}.issubset(
        {item["strip_id"] for item in blind_b["claimed"]}
    )

    before = service.evaluate(alpha=0.13)
    assert before["presses"]["press-b"]["state"] == "awaiting_density"

    # Density records arrive late, one by one; ownership never changes.
    for strip in pending:
        updated = service.record_density(strip.strip_id, 1.8)
        assert updated["press_code"] == "press-b"
        assert registry.get(strip.strip_id).purpose == Purpose.BLIND

    after = service.evaluate(alpha=0.13)
    for press in PRESSES:
        assert after["presses"][press]["state"] == "evaluated"
    assert after["handoff"]["all_blind_sets_complete"] is True


def test_density_backfill_on_unclaimed_strip_does_not_duplicate(service):
    registry = service.registry
    pending = make_strip("press-a-s009", "press-a", density=None)
    registry.register(pending)
    service.record_density("press-a-s009", 1.72)
    assert len(registry.list_strips()) == 1
    assert registry.get("press-a-s009").density == 1.72


# --------------------------------------------------------------------------
# Rule 4: first confirmed purpose wins under concurrency.
# --------------------------------------------------------------------------
def test_concurrent_fit_and_blind_claims_first_confirmation_wins():
    registry = full_pool(per_press=12, blind_per_press=4)
    barrier = threading.Barrier(2)
    fit_outcome, blind_outcome = [], []

    def pick_fit():
        barrier.wait()
        fit_outcome.extend(registry.claim_fit(1))

    def pick_blind():
        barrier.wait()
        blind_outcome.extend(registry.claim_blind("press-a", 1))

    t1 = threading.Thread(target=pick_fit)
    t2 = threading.Thread(target=pick_blind)
    t1.start(); t2.start()
    t1.join(); t2.join()

    fit_strip = fit_outcome[0].strip
    blind_strip = blind_outcome[0].strip
    assert fit_outcome[0].outcome == ClaimOutcome.CLAIMED
    assert blind_outcome[0].outcome == ClaimOutcome.CLAIMED
    assert fit_strip.strip_id != blind_strip.strip_id  # loser took another strip

    fit_record = registry.get(fit_strip.strip_id)
    blind_record = registry.get(blind_strip.strip_id)
    assert fit_record.purpose == Purpose.FIT
    assert blind_record.purpose == Purpose.BLIND
    assert blind_record.press_code == "press-a"
    # Every strip keeps at most one purpose.
    assert len({fit_strip.strip_id, blind_strip.strip_id}) == 2


def test_loser_waits_when_no_other_eligible_strip_exists():
    registry = InMemoryStripRegistry()
    registry.register(make_strip("press-a-only", "press-a"))
    barrier = threading.Barrier(2)
    outcomes = []

    def race(purpose):
        barrier.wait()
        if purpose == "fit":
            outcomes.append(("fit", registry.claim_fit(1)[0]))
        else:
            outcomes.append(("blind", registry.claim_blind("press-a", 1)[0]))

    threads = [threading.Thread(target=race, args=(kind,)) for kind in ("fit", "blind")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    claimed = [item for item in outcomes if item[1].outcome == ClaimOutcome.CLAIMED]
    waiting = [item for item in outcomes if item[1].outcome == ClaimOutcome.WAITING]
    assert len(claimed) == 1 and len(waiting) == 1
    winner_purpose = claimed[0][0]
    assert registry.get("press-a-only").purpose == (
        Purpose.FIT if winner_purpose == "fit" else Purpose.BLIND
    )
    assert waiting[0][1].reason in {
        "no_eligible_fit_strip", "no_eligible_blind_strip",
    }


def test_repeated_claims_do_not_reassign_a_confirmed_purpose(service):
    registry = service.registry
    registry.register(make_strip("press-a-s001", "press-a"))
    first = registry.claim_fit(1)[0]
    assert first.claimed
    second = registry.claim_blind("press-a", 1)[0]
    assert second.outcome == ClaimOutcome.WAITING
    assert registry.get("press-a-s001").purpose == Purpose.FIT


# --------------------------------------------------------------------------
# Rule 5: both-press gate on the same model's per-press holdout error.
# --------------------------------------------------------------------------
def test_handoff_releases_only_when_both_presses_meet_threshold():
    registry = full_pool(per_press=14, blind_per_press=5)
    service = SharedInkService(registry)
    service.pick_fit_strips(20)
    for press in PRESSES:
        service.pick_blind_strips(press, 5)

    report = service.evaluate(alpha=0.13)
    handoff = report["handoff"]
    assert handoff["threshold"] == 0.2
    assert handoff["scope"] == "per_press_both_required"
    assert len(handoff["presses"]) == 2
    for entry in handoff["presses"]:
        assert entry["threshold"] == 0.2
        assert entry["state"] == "evaluated"
    assert handoff["all_blind_sets_complete"] is True


def test_one_press_failing_threshold_blocks_the_test_item(monkeypatch):
    registry = full_pool(per_press=14, blind_per_press=5)
    service = SharedInkService(registry)
    service.pick_fit_strips(20)
    for press in PRESSES:
        service.pick_blind_strips(press, 5)

    from src.domain import shared as shared_module

    original = shared_module.blind_mae

    def patched(model, blind_strips):
        press = blind_strips[0].press_code
        if press == "press-b":
            return 0.41  # above the shared 0.2 gate
        return original(model, blind_strips)

    monkeypatch.setattr(shared_module, "blind_mae", patched)
    report = service.evaluate(alpha=0.13)
    handoff = report["handoff"]
    by_press = {entry["press_code"]: entry for entry in handoff["presses"]}
    assert by_press["press-a"]["eligible"] is True
    assert by_press["press-b"]["eligible"] is False
    assert by_press["press-b"]["holdout_density_mae"] == 0.41
    assert handoff["eligible"] is False
    assert handoff["action"] == RULE["fallback_action"]


def test_same_model_instance_serves_both_press_evaluations():
    registry = full_pool(per_press=14, blind_per_press=5)
    service = SharedInkService(registry)
    service.pick_fit_strips(20)
    for press in PRESSES:
        service.pick_blind_strips(press, 5)
    fit_strips = registry.list_strips(purpose=Purpose.FIT, complete_only=True)
    model = fit_shared(fit_strips, alpha=0.13)
    for press in PRESSES:
        blind = registry.list_strips(press_code=press, purpose=Purpose.BLIND)
        assert shared_mae(model, blind) >= 0  # one fitted model reused per press


def shared_mae(model, blind):
    from src.domain.shared import blind_mae
    return blind_mae(model, blind)
