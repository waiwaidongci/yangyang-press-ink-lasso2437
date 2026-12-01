"""Fit one shared ink table on both presses; blind-validate per press.

The model is trained once on the combined fit pool (strips from both presses),
then each press is blind-validated only against its own blind strips. A strip
that entered the fit pool never appears in either blind set — the registry's
purpose assignment is the single source of that split.
"""
from dataclasses import dataclass, asdict

import numpy as np
from sklearn.linear_model import Lasso, Ridge
from sklearn.preprocessing import StandardScaler

from src.domain.algorithm import CHANNELS, DRAW_PAIRS, STABLE_AT
from src.domain.numeric import matrix, number
from src.domain.press import (
    HOLDOUT_MAE_LIMIT,
    MIN_BLIND_PER_PRESS,
    MIN_FIT_PER_PRESS,
    PRESSES,
    Purpose,
    Strip,
)


@dataclass
class SharedModel:
    scaler: StandardScaler
    ridge: Ridge
    retained: list[str]
    alpha: float
    fit_count: int
    fit_per_press: dict[str, int]


def fit_shared(fit_strips: list[Strip], alpha: float) -> SharedModel:
    if len(fit_strips) < MIN_FIT_PER_PRESS * len(PRESSES):
        raise ValueError(
            f"Shared fit needs at least {MIN_FIT_PER_PRESS} strips per press "
            f"({MIN_FIT_PER_PRESS * len(PRESSES)} combined)."
        )
    per_press = {press: 0 for press in PRESSES}
    for strip in fit_strips:
        if strip.purpose != Purpose.FIT:
            raise ValueError(f"Strip {strip.strip_id} is not assigned to the fit pool.")
        if not strip.has_density:
            raise ValueError(f"Fit strip {strip.strip_id} is missing its density record.")
        per_press[strip.press_code] += 1
    for press, count in per_press.items():
        if count < MIN_FIT_PER_PRESS:
            raise ValueError(f"Press {press} contributes only {count} fit strips; minimum is {MIN_FIT_PER_PRESS}.")

    features = matrix([asdict(strip) for strip in fit_strips], CHANNELS)
    response = np.asarray([strip.density for strip in fit_strips], dtype=float)
    if np.ptp(response) < 1e-8:
        raise ValueError("The combined fit pool must include multiple ink optical densities.")

    rng = np.random.default_rng(3851)
    counts = np.zeros(len(CHANNELS), dtype=int)
    coefficient_samples = []
    for _ in range(DRAW_PAIRS):
        permutation = rng.permutation(len(fit_strips))
        for sample in np.array_split(permutation, 2):
            scaled = StandardScaler().fit_transform(features[sample])
            lasso = Lasso(alpha=alpha, max_iter=5000).fit(scaled, response[sample])
            counts += np.abs(lasso.coef_) > 1e-7
            coefficient_samples.append(lasso.coef_)
    share = counts / (DRAW_PAIRS * 2)
    retained_mask = share >= STABLE_AT
    if not np.any(retained_mask):
        raise ValueError("No channel is selected consistently. Review the drawdowns or lower alpha.")

    scaler = StandardScaler().fit(features[:, retained_mask])
    ridge = Ridge(alpha=0.1).fit(scaler.transform(features[:, retained_mask]), response)
    retained = [channel for i, channel in enumerate(CHANNELS) if retained_mask[i]]
    return SharedModel(
        scaler=scaler, ridge=ridge, retained=retained, alpha=alpha,
        fit_count=len(fit_strips), fit_per_press=per_press,
    )


def blind_mae(model: SharedModel, blind_strips: list[Strip]) -> float:
    if not blind_strips:
        raise ValueError("No blind strips were claimed for this press.")
    for strip in blind_strips:
        if strip.purpose != Purpose.BLIND:
            raise ValueError(f"Strip {strip.strip_id} is not assigned to a blind pool.")
    complete = [strip for strip in blind_strips if strip.has_density]
    if len(complete) < MIN_BLIND_PER_PRESS:
        raise ValueError(
            f"Blind validation waits: only {len(complete)} of {len(blind_strips)} blind "
            "strips carry a density record."
        )
    features = matrix([asdict(strip) for strip in complete], CHANNELS)
    actual = np.asarray([strip.density for strip in complete], dtype=float)
    retained_idx = [CHANNELS.index(channel) for channel in model.retained]
    predicted = model.ridge.predict(model.scaler.transform(features[:, retained_idx]))
    return number(float(np.mean(np.abs(actual - predicted))))


def evaluate_presses(model: SharedModel, all_strips: list[Strip]) -> dict:
    """Run the same model on each press's own blind set and gate both at once."""
    fit_ids = {strip.strip_id for strip in all_strips if strip.purpose == Purpose.FIT}
    per_press = {}
    all_complete = True
    all_eligible = True
    for press in PRESSES:
        blind = [s for s in all_strips if s.press_code == press and s.purpose == Purpose.BLIND]
        # Hard invariant: no fit-used strip may enter any blind set.
        leaked = fit_ids.intersection(s.strip_id for s in blind)
        if leaked:
            raise ValueError(f"Fit strips leaked into {press} blind pool: {sorted(leaked)}")
        complete = [s for s in blind if s.has_density]
        waiting = [s for s in blind if not s.has_density]
        entry = {
            "blind_claimed": len(blind),
            "blind_complete": len(complete),
            "blind_waiting_density": [s.strip_id for s in waiting],
            "threshold": HOLDOUT_MAE_LIMIT,
        }
        if waiting or len(complete) < MIN_BLIND_PER_PRESS:
            all_complete = False
            entry["state"] = "awaiting_density"
            entry["holdout_density_mae"] = None
            entry["eligible"] = False
        else:
            mae = blind_mae(model, blind)
            eligible = mae <= HOLDOUT_MAE_LIMIT
            all_eligible = all_eligible and eligible
            entry.update(
                state="evaluated", holdout_density_mae=mae, eligible=eligible,
                action="publish_ink_adjustment_channels" if eligible else "recheck_ink_drawdown_signals",
            )
        per_press[press] = entry
    return {
        "per_press": per_press,
        "all_blind_sets_complete": all_complete,
        "eligible": all_complete and all_eligible,
    }
