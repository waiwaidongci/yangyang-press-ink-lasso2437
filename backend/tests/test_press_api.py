"""End-to-end HTTP coverage of the two-press workflow rules."""
import pytest
from fastapi.testclient import TestClient

from src.app import app
from src.domain.registry_memory import InMemoryStripRegistry
from src.principal import current_user
from tests.factories import make_strip
from src.domain.press import PRESSES


ANALYST = {"id": "11111111-1111-1111-1111-111111111111", "username": "analyst", "role": "analyst"}
READER = {"id": "22222222-2222-2222-2222-222222222222", "username": "reader", "role": "reader"}


@pytest.fixture
def client(monkeypatch):
    registry = InMemoryStripRegistry()
    app.state.registry = registry
    # require() closes over current_user, so overriding the shared dependency
    # changes both authentication and the role check.
    app.dependency_overrides[current_user] = lambda: ANALYST
    # No PostgreSQL in the test environment: lifespan only needs open/close no-ops.
    monkeypatch.setattr("src.lifecycle.pool.open", lambda wait=False: None)
    monkeypatch.setattr("src.lifecycle.pool.close", lambda: None)
    monkeypatch.setattr("src.lifecycle.migrate", lambda: None)
    monkeypatch.setattr("src.lifecycle.client.close", lambda: None)
    try:
        with TestClient(app) as test_client:
            yield test_client, registry
    finally:
        app.dependency_overrides.pop(current_user, None)


def strip_payload(strip, press_code):
    return {
        "press_code": press_code,
        "batch": strip.batch,
        "strip": {
            "id": strip.strip_id,
            "viscosity_s": strip.viscosity_s,
            "humidity_pct": strip.humidity_pct,
            "ink_temp_c": strip.ink_temp_c,
            "press_speed": strip.press_speed,
            "return_flow_ml": strip.return_flow_ml,
            "mix_minutes": strip.mix_minutes,
            "density": strip.density,
        },
    }


def seed_complete_pool(client, registry, per_press=12, blind=4):
    rng_seed = 99
    import numpy as np
    rng = np.random.default_rng(rng_seed)
    rows = []
    for press in PRESSES:
        for i in range(per_press + blind):
            strip = make_strip(f"{press}-http-{i:03d}", press, rng=rng)
            rows.append(strip_payload(strip, press))
    response = client.post("/api/press-ink/batches", json={"batch": "b1", "rows": rows})
    assert response.status_code == 202, response.text
    return registry


def test_batch_ingest_dedup_and_ownership_conflict(client):
    test_client, _ = client
    strip = make_strip("a-001", "press-a", density=1.9)
    body = {"batch": "morning", "rows": [strip_payload(strip, "press-a")]}
    first = test_client.post("/api/press-ink/batches", json=body)
    assert first.status_code == 202
    assert len(first.json()["accepted"]) == 1

    # Same strip again -> duplicate, no second row.
    second = test_client.post("/api/press-ink/batches", json=body)
    assert second.json()["accepted"] == []
    assert len(second.json()["duplicates"]) == 1

    # Same id claimed by the other press -> rejected, ownership stays.
    foreign = make_strip("a-001", "press-b", density=2.0)
    conflict = test_client.post(
        "/api/press-ink/batches",
        json={"batch": "backfill", "rows": [strip_payload(foreign, "press-b")]},
    )
    assert conflict.json()["ownership_conflicts"][0]["strip_id"] == "a-001"


def test_full_fit_blind_evaluate_handoff_flow(client):
    test_client, _ = client
    seed_complete_pool(test_client, None)

    fit = test_client.post("/api/press-ink/claims/fit", json={"count": 16})
    assert fit.status_code == 202
    assert len(fit.json()["claimed"]) == 16

    for press in PRESSES:
        blind = test_client.post(f"/api/press-ink/claims/blind/{press}", json={"count": 4})
        assert blind.status_code == 202
        assert all(item["press_code"] == press for item in blind.json()["claimed"])

    evaluation = test_client.post("/api/press-ink/evaluation", json={"alpha": 0.13})
    assert evaluation.status_code == 200, evaluation.text
    body = evaluation.json()
    handoff = body["handoff"]
    assert len(handoff["presses"]) == 2
    assert handoff["all_blind_sets_complete"] is True
    for entry in handoff["presses"]:
        assert entry["threshold"] == 0.2
        assert entry["state"] == "evaluated"


def test_late_density_blocks_handoff_until_complete(client):
    test_client, registry = client
    import numpy as np
    rng = np.random.default_rng(7)
    rows = []
    pending_ids = []
    # Each press gets 18 complete strips plus press-b's 2 strips whose density
    # records are still in transit. IDs 018/019 sort inside the blind remainder.
    for press in PRESSES:
        for i in range(18):
            strip = make_strip(f"{press}-late-{i:03d}", press, rng=rng)
            rows.append(strip_payload(strip, press))
    for i in range(2):
        strip = make_strip(f"press-b-late-{18 + i:03d}", "press-b", density=None, rng=rng)
        rows.append(strip_payload(strip, "press-b"))
        pending_ids.append(strip.strip_id)
    test_client.post("/api/press-ink/batches", json={"batch": "b1", "rows": rows})

    test_client.post("/api/press-ink/claims/fit", json={"count": 20})
    test_client.post("/api/press-ink/claims/blind/press-a", json={"count": 8})
    blind_b = test_client.post("/api/press-ink/claims/blind/press-b", json={"count": 10})
    assert blind_b.status_code == 202
    assert set(pending_ids).issubset(
        {item["strip_id"] for item in blind_b.json()["claimed"]}
    )

    waiting = test_client.post("/api/press-ink/evaluation", json={"alpha": 0.01}).json()
    assert waiting["handoff"]["action"] == "wait_for_late_density_records"
    assert set(waiting["presses"]["press-b"]["blind_waiting_density"]) == set(pending_ids)

    for strip_id in pending_ids:
        response = test_client.post(
            f"/api/press-ink/strips/{strip_id}/density", json={"density": 1.8},
        )
        assert response.status_code == 200
        assert response.json()["press_code"] == "press-b"

    complete = test_client.post("/api/press-ink/evaluation", json={"alpha": 0.01}).json()
    assert complete["handoff"]["all_blind_sets_complete"] is True
    assert complete["handoff"]["presses"][1]["press_code"] == "press-b"


def test_reader_cannot_claim_and_summary_is_readable(client):
    test_client, _ = client
    app.dependency_overrides[current_user] = lambda: READER
    try:
        denied = test_client.post("/api/press-ink/claims/fit", json={"count": 1})
        assert denied.status_code == 403
        summary = test_client.get("/api/press-ink/summary")
        assert summary.status_code == 200
        assert set(summary.json()["counts"]) == set(PRESSES)
    finally:
        app.dependency_overrides[current_user] = lambda: ANALYST


def test_unknown_press_is_rejected(client):
    test_client, _ = client
    response = test_client.post("/api/press-ink/claims/blind/press-c", json={"count": 1})
    assert response.status_code == 422
    assert response.json()["code"] == "unknown_press"
