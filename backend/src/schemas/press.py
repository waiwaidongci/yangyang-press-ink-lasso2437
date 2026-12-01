"""Request and response shapes for the two-press shared ink table."""
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from src.domain.press import PRESSES
from src.schemas.strip_observation import StripObservation

PressCode = Literal["press-a", "press-b"]


class StripInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    press_code: PressCode
    # Batch the strip arrived in; later batches may re-send the same strip.
    batch: str = Field(min_length=1, max_length=80)
    # Density may be absent when the measurement record is still in transit.
    strip: StripObservation


class BatchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    batch: str = Field(min_length=1, max_length=80)
    rows: list[StripInput] = Field(min_length=1, max_length=5000)


class DensityInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    density: float = Field(ge=0, le=5)


class FitClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int = Field(ge=1, le=500)


class BlindClaimInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    count: int = Field(ge=1, le=500)


class EvaluateInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Small shared fit pools need a weaker lower bound than the single-press run.
    alpha: float = Field(0.13, ge=0.001, le=0.5)
