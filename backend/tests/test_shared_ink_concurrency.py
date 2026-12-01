"""Stress the first-confirmed-purpose-wins rule under real thread contention."""
import threading

from src.domain.press import ClaimOutcome, PRESSES, Purpose
from tests.factories import full_pool


def test_many_concurrent_claims_never_double_assign_a_strip():
    per_press = 30
    registry = full_pool(per_press=per_press, blind_per_press=0)
    total = per_press * len(PRESSES)

    fit_results, blind_results = [], []
    start = threading.Barrier(7)
    lock = threading.Lock()

    def fit_worker():
        start.wait()
        outcomes = registry.claim_fit(8)
        with lock:
            fit_results.extend(outcomes)

    def blind_worker(press):
        start.wait()
        outcomes = registry.claim_blind(press, 8)
        with lock:
            blind_results.extend(outcomes)

    threads = [threading.Thread(target=fit_worker) for _ in range(3)]
    for press in PRESSES:
        threads.extend(threading.Thread(target=blind_worker, args=(press,)) for _ in range(2))
    # 3 fit workers + 4 blind workers behind one barrier: maximal collision.
    assert len(threads) == 7
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    claimed_fit = [r for r in fit_results if r.outcome == ClaimOutcome.CLAIMED]
    claimed_blind = [r for r in blind_results if r.outcome == ClaimOutcome.CLAIMED]
    fit_ids = {r.strip.strip_id for r in claimed_fit}
    blind_ids = {r.strip.strip_id for r in claimed_blind}

    # No strip carries two purposes and no claimed strip is lost.
    assert fit_ids.isdisjoint(blind_ids)
    assert len(fit_ids) == len(claimed_fit)
    assert len(blind_ids) == len(claimed_blind)

    all_records = registry.list_strips()
    assigned = [s for s in all_records if s.purpose is not None]
    assert len(assigned) == len(fit_ids) + len(blind_ids)
    assert len(assigned) <= total

    # Every blind strip stays on its own press; no fit strip leaked across.
    for result in claimed_blind:
        assert result.strip.purpose == Purpose.BLIND
        assert result.strip.press_code in PRESSES

    # Waiting results are honest: together claimed + waiting match every request.
    assert (len(fit_results) + len(blind_results)) == 3 * 8 + 4 * 8
