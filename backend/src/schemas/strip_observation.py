"""Observation contract for drawdown strips.

Unlike the single-press batch contract, a strip can arrive before its density
measurement, so ``density`` is optional here; the registry keeps the strip
owned by its original press while the late record is awaited.
"""
from pydantic import BaseModel, ConfigDict, Field


class StripObservation(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False, strict=True)
    id: str = Field(min_length=1, max_length=48, pattern=r"^[A-Za-z0-9._-]+$")
    viscosity_s: float = Field(ge=10, le=150)
    humidity_pct: float = Field(ge=0, le=100)
    ink_temp_c: float = Field(ge=5, le=65)
    press_speed: float = Field(ge=0, le=20000)
    return_flow_ml: float = Field(ge=0, le=2000)
    mix_minutes: float = Field(ge=0, le=90)
    density: float | None = Field(default=None, ge=0, le=5)
