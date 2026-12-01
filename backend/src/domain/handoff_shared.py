"""Handoff gate for the two-press shared ink adjustment table.

The same fitted model must clear the original threshold on each press's own
blind set. Both presses have to pass; one press failing blocks the test item.
"""
from src.domain.press import HOLDOUT_MAE_LIMIT, PRESSES


RULE = {
    "metric": "holdout_density_mae",
    "operator": "<=",
    "threshold": HOLDOUT_MAE_LIMIT,
    "scope": "per_press_both_required",
    "success_action": "publish_shared_ink_adjustment_table",
    "fallback_action": "recheck_ink_drawdown_signals",
    "waiting_action": "wait_for_late_density_records",
}


def handoff(evaluation: dict) -> dict:
    per_press = evaluation["per_press"]
    press_results = []
    for press in PRESSES:
        entry = per_press[press]
        press_results.append({
            "press_code": press,
            "state": entry["state"],
            "holdout_density_mae": entry["holdout_density_mae"],
            "threshold": HOLDOUT_MAE_LIMIT,
            "eligible": entry["eligible"],
            "blind_complete": entry["blind_complete"],
            "blind_claimed": entry["blind_claimed"],
            "waiting_density": entry["blind_waiting_density"],
        })
    if not evaluation["all_blind_sets_complete"]:
        action = RULE["waiting_action"]
    else:
        action = RULE["success_action"] if evaluation["eligible"] else RULE["fallback_action"]
    return {
        **RULE,
        "presses": press_results,
        "all_blind_sets_complete": evaluation["all_blind_sets_complete"],
        "eligible": evaluation["eligible"],
        "action": action,
    }
