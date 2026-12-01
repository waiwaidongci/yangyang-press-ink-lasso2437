"""HTTP surface for the two-press shared ink adjustment table.

The registry is injected via ``app.state.registry`` so tests can run the full
router against the in-memory implementation without PostgreSQL or Redis.
"""
from typing import Annotated

from fastapi import APIRouter, Depends, Query, Request

from src.domain.press import PRESSES, Purpose, Strip
from src.enums import Role
from src.errors import Problem
from src.principal import current_user, require
from src.schemas.press import (
    BatchInput,
    BlindClaimInput,
    DensityInput,
    EvaluateInput,
    FitClaimInput,
)
from src.services.shared_ink import SharedInkService


router = APIRouter(prefix="/press-ink", tags=["Two-press shared ink table"])


def get_service(request: Request) -> SharedInkService:
    registry = getattr(request.app.state, "registry", None)
    if registry is None:
        raise Problem(503, "registry_unavailable", "Strip registry is not configured.")
    return SharedInkService(registry)


def to_strip(item, batch: str) -> Strip:
    row = item.strip.model_dump()
    return Strip(
        strip_id=row.pop("id"), press_code=item.press_code, batch=batch,
        density=row.pop("density"), **row,
    )


@router.post("/batches", status_code=202)
def ingest_batch(data: BatchInput, request: Request, _user=Depends(require(Role.ANALYST))):
    rows = [to_strip(item, data.batch) for item in data.rows]
    return get_service(request).ingest_batch(data.batch, rows)


@router.post("/strips/{strip_id}/density", status_code=200)
def record_density(strip_id: str, data: DensityInput, request: Request,
                   _user=Depends(require(Role.ANALYST))):
    try:
        return get_service(request).record_density(strip_id, data.density)
    except KeyError:
        raise Problem(404, "strip_missing", "That drawdown strip was never registered.") from None


@router.post("/claims/fit", status_code=202)
def claim_fit(data: FitClaimInput, request: Request, _user=Depends(require(Role.ANALYST))):
    return get_service(request).pick_fit_strips(data.count)


@router.post("/claims/blind/{press_code}", status_code=202)
def claim_blind(press_code: str, data: BlindClaimInput, request: Request,
                _user=Depends(require(Role.ANALYST))):
    if press_code not in PRESSES:
        raise Problem(422, "unknown_press", f"press_code must be one of {PRESSES}.")
    return get_service(request).pick_blind_strips(press_code, data.count)


@router.post("/evaluation")
def evaluate(data: EvaluateInput, request: Request, _user=Depends(require(Role.ANALYST))):
    try:
        return get_service(request).evaluate(data.alpha)
    except ValueError as error:
        raise Problem(422, "evaluation_not_ready", str(error)) from None


@router.get("/strips")
def list_strips(
    request: Request,
    press_code: str | None = None,
    purpose: str | None = None,
    complete_only: bool = False,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
    offset: Annotated[int, Query(ge=0)] = 0,
    _user=Depends(current_user),
):
    if press_code is not None and press_code not in PRESSES:
        raise Problem(422, "unknown_press", f"press_code must be one of {PRESSES}.")
    if purpose is not None and purpose not in ("fit", "blind"):
        raise Problem(422, "unknown_purpose", "purpose must be 'fit' or 'blind'.")
    service = get_service(request)
    strips = service.registry.list_strips(
        press_code=press_code,
        purpose=Purpose(purpose) if purpose else None,
        complete_only=complete_only,
    )
    page = strips[offset:offset + limit]
    return {
        "total": len(strips), "offset": offset, "limit": limit,
        "items": [{
            "strip_id": s.strip_id, "press_code": s.press_code, "batch": s.batch,
            "purpose": s.purpose.value if s.purpose else None,
            "density_present": s.has_density, "status": s.status.value,
        } for s in page],
    }


@router.get("/summary")
def summary(request: Request, _user=Depends(current_user)):
    return get_service(request).press_summary()
