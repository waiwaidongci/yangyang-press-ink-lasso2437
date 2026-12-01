"""Deterministic strip builders shared by the two-press workflow tests."""
import numpy as np

from src.domain.press import PRESSES, Strip
from src.domain.registry_memory import InMemoryStripRegistry


CHANNELS = ("viscosity_s", "humidity_pct", "ink_temp_c",
            "press_speed", "return_flow_ml", "mix_minutes")
# Sentinel: None would be ambiguous with "generate a density" in make_strip.
MISSING = object()


def make_strip(strip_id: str, press_code: str, batch: str = "b1",
               density=MISSING, rng: np.random.Generator | None = None) -> Strip:
    rng = rng or np.random.default_rng(abs(hash(strip_id)) % (2**32))
    viscosity = float(rng.uniform(40, 93))
    humidity = float(rng.uniform(32, 72))
    temp = float(rng.uniform(16, 31))
    speed = float(rng.uniform(4100, 8500))
    flow = float(420 + 2.1 * viscosity + rng.normal(0, 50))
    mix = float(rng.uniform(9, 39))
    if density is MISSING:
        density = float(
            1.55 + 0.026 * (viscosity - 60) - 0.071 * (temp - 23)
            + 0.004 * (humidity - 50) + rng.normal(0, 0.05)
        )
    return Strip(
        strip_id=strip_id, press_code=press_code, batch=batch,
        viscosity_s=viscosity, humidity_pct=humidity, ink_temp_c=temp,
        press_speed=speed, return_flow_ml=flow, mix_minutes=mix, density=density,
    )


def press_strips(press_code: str, n: int, start: int = 0,
                 batch: str = "b1", missing_density: int = 0) -> list[Strip]:
    """Build ``n`` strips; the first ``missing_density`` have no density record."""
    rng = np.random.default_rng(1000 + start + (7 if press_code == "press-b" else 0))
    rows = []
    for i in range(n):
        strip = make_strip(f"{press_code}-s{start + i:03d}", press_code, batch, rng=rng)
        if i < missing_density:
            strip = Strip(**{**strip.__dict__, "density": None})
        rows.append(strip)
    return rows

def full_pool(per_press: int = 12, blind_per_press: int = 4) -> InMemoryStripRegistry:
    """Registry holding enough complete strips for a full fit + blind cycle."""
    registry = InMemoryStripRegistry()
    rng = np.random.default_rng(4242)
    for press in PRESSES:
        for i in range(per_press + blind_per_press):
            registry.register(make_strip(f"{press}-s{i:03d}", press, rng=rng))
    return registry
