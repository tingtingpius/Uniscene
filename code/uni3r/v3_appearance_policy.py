"""Opt-in appearance patience with independent geometry/semantic guardrails."""
import copy
import math

from uni3r.v3_selection import CAMERA_RAYS_CONTRACT, validation_score

APPEARANCE_POLICY_CONTRACT = "target_appearance_primary_guarded_v1"


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Nonfinite appearance policy metric")
    return value


def _guard_metrics(result):
    metrics = {}
    pointcloud = result.get("aligned_pointcloud") or {}
    for view in ("observed", "target"):
        depth = result[view]["geometry"]["median_aligned"]
        metrics[view] = dict(mIoU=_finite(result[view]["semantics"]["mIoU"]),
                             AbsRel=_finite(depth["AbsRel"]))
        key = "observed_reconstruction" if view == "observed" else "target"
        cd = pointcloud.get(key, {}).get("CD_m")
        if cd is not None:
            metrics[view]["CD_m"] = _finite(cd)
        if not 0 <= metrics[view]["mIoU"] <= 1 or metrics[view]["AbsRel"] < 0:
            raise ValueError("Invalid semantic/depth guardrail metric")
        if metrics[view].get("CD_m", 0) < 0:
            raise ValueError("Negative point-cloud distance")
    return metrics


def _task_scores(result):
    _, appearance, _ = validation_score(result)
    depth = result["target"]["geometry"]["median_aligned"]
    return dict(appearance=appearance,
                geometry=_finite(depth["delta_1.25"]) - _finite(depth["AbsRel"]),
                semantic=_finite(result["target"]["semantics"]["mIoU"]))


def new_state(baseline, step=0):
    if not isinstance(step, int) or step < 0:
        raise ValueError("Baseline step must be a nonnegative integer")
    scores = _task_scores(baseline)
    return dict(contract=APPEARANCE_POLICY_CONTRACT,
                baseline_step=step, last_step=step, evaluations=0,
                baseline=_guard_metrics(baseline),
                significant_appearance=scores["appearance"],
                best_appearance=scores["appearance"],
                best_eligible_appearance=scores["appearance"],
                best_eligible_step=step,
                best_tasks=scores,
                counters=dict(appearance=0, geometry=0, semantic=0))


def restored_appearance_state(saved):
    """A contract change needs a fresh baseline; a regular resume keeps patience."""
    if (saved.get("appearance_policy_contract") != APPEARANCE_POLICY_CONTRACT or
            saved.get("camera_rays_contract") != CAMERA_RAYS_CONTRACT):
        return None, True
    state = copy.deepcopy(saved.get("appearance_policy_state"))
    required = {"contract", "baseline_step", "last_step", "evaluations", "baseline",
                "significant_appearance", "best_appearance", "best_eligible_appearance",
                "best_eligible_step", "best_tasks", "counters"}
    if not isinstance(state, dict) or not required <= state.keys():
        raise ValueError("Checkpoint appearance policy state is incomplete")
    if state["contract"] != APPEARANCE_POLICY_CONTRACT:
        raise ValueError("Checkpoint appearance policy contracts disagree")
    for key in ("significant_appearance", "best_appearance", "best_eligible_appearance"):
        _finite(state[key])
    for task in ("appearance", "geometry", "semantic"):
        _finite(state["best_tasks"][task])
        if not isinstance(state["counters"][task], int) or state["counters"][task] < 0:
            raise ValueError("Invalid checkpoint appearance policy counter")
    return state, False


def update_state(state, result, step, *, min_delta=.001, lr_patience=2, stop_patience=4):
    """Return a copy and decisions; only appearance controls LR and stopping."""
    if not math.isfinite(min_delta) or min_delta < 0:
        raise ValueError("Appearance min_delta must be finite and nonnegative")
    if not 0 < lr_patience < stop_patience:
        raise ValueError("Patience must satisfy 0 < lr_patience < stop_patience")
    if not isinstance(step, int) or step <= state["last_step"]:
        raise ValueError("Validation steps must advance; duplicate evaluation is not an update")
    scores = _task_scores(result)
    guards = _guard_metrics(result)
    updated = copy.deepcopy(state)
    improved = scores["appearance"] > state["significant_appearance"] + min_delta
    if improved:
        updated["significant_appearance"] = scores["appearance"]
    for task, value in scores.items():
        task_improved = improved if task == "appearance" else value > state["best_tasks"][task]
        updated["counters"][task] = 0 if task_improved else state["counters"][task] + 1
        updated["best_tasks"][task] = max(value, state["best_tasks"][task])
    updated["best_appearance"] = max(scores["appearance"], state["best_appearance"])
    reasons = []
    for view in ("observed", "target"):
        baseline = state["baseline"][view]
        current = guards[view]
        if current["mIoU"] < baseline["mIoU"] - .02:
            reasons.append(f"{view}.mIoU dropped by more than 0.02")
        if current["AbsRel"] > baseline["AbsRel"] * 1.1:
            reasons.append(f"{view}.AbsRel increased by more than 10%")
        if "CD_m" in baseline:
            if "CD_m" not in current:
                reasons.append(f"{view}.CD_m missing relative to baseline")
            elif current["CD_m"] > baseline["CD_m"] * 1.1:
                reasons.append(f"{view}.CD_m increased by more than 10%")
    eligible = not reasons
    save_best = eligible and scores["appearance"] > state["best_eligible_appearance"]
    if save_best:
        updated["best_eligible_appearance"] = scores["appearance"]
        updated["best_eligible_step"] = step
    updated["last_step"] = step
    updated["evaluations"] += 1
    stalled = updated["counters"]["appearance"]
    stop = stalled >= stop_patience
    return updated, dict(improved=improved, eligible=eligible, reasons=reasons,
                         save_best_appearance=save_best,
                         reduce_lr=bool(stalled and stalled % lr_patience == 0 and not stop),
                         stop=stop, counters=copy.deepcopy(updated["counters"]),
                         appearance=scores["appearance"])


def reduced_learning_rates(current, floors):
    """Halve toward a floor; resuming an already lower LR never raises it."""
    if len(current) != len(floors):
        raise ValueError("One explicit LR floor is required per optimizer group")
    result = []
    for lr, floor in zip(current, floors):
        lr, floor = _finite(lr), _finite(floor)
        if lr <= 0 or floor <= 0:
            raise ValueError("Learning rates and floors must be positive")
        result.append(min(lr, max(lr * .5, floor)))
    return result
