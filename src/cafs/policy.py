from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .features import CausalFeatureExtractor
from .oracle import CounterfactualOracle, ScheduleResult, schedule_cost
from .scheduler.model import SchedulerRuntime
from .types import CostArtifact, DenseSequence


@dataclass(frozen=True)
class Decision:
    i: int
    k: int
    budget_before: int
    action: int
    predicted_advantage: float | None
    capture_probability: float | None
    forced: bool


@dataclass(frozen=True)
class ReplayResult:
    schedule: tuple[int, ...]
    cost: float
    budget: int
    decisions: tuple[Decision, ...]


def replay_scheduler(
    sequence: DenseSequence,
    artifact: CostArtifact,
    budget: int,
    scheduler: SchedulerRuntime,
    extractor: CausalFeatureExtractor | None = None,
    score_threshold: float | None = None,
) -> ReplayResult:
    extractor = extractor or CausalFeatureExtractor()
    active_scheduler = (
        scheduler.runtime_for_budget(budget)
        if hasattr(scheduler, "runtime_for_budget")
        else scheduler
    )
    if active_scheduler.feature_names != extractor.feature_names:
        raise ValueError("Scheduler checkpoint and feature extractor schemas differ.")

    def predict(i: int, k: int, b: int) -> tuple[float, float]:
        features = extractor.extract(sequence, artifact.candidate_grid, i, k, b)
        return active_scheduler.predict(features)

    threshold = (
        active_scheduler.threshold_for_budget(budget)
        if score_threshold is None
        else float(score_threshold)
    )
    return replay_policy(artifact, budget, predict, score_threshold=threshold)


def replay_policy(
    artifact: CostArtifact,
    budget: int,
    predictor: Callable[[int, int, int], tuple[float, float]],
    *,
    score_threshold: float = 0.0,
) -> ReplayResult:
    """Sign-greedy control with exact feasibility from system constraints."""

    oracle = CounterfactualOracle(artifact.costs)
    latest, remaining = 0, int(budget)
    selected = [0]
    decisions = []
    for k in range(1, oracle.last):
        can_skip, can_capture = oracle.feasible_actions(latest, k, remaining)
        if not can_skip and not can_capture:
            raise RuntimeError(f"No feasible action at state {(latest, k, remaining)}.")
        predicted_advantage: float | None = None
        probability: float | None = None
        forced = can_skip != can_capture
        if can_capture and not can_skip:
            action = 1
        elif can_skip and not can_capture:
            action = 0
        else:
            predicted_advantage, probability = predictor(latest, k, remaining)
            action = int(predicted_advantage >= score_threshold)
        decisions.append(
            Decision(
                latest,
                k,
                remaining,
                action,
                predicted_advantage,
                probability,
                forced,
            )
        )
        if action:
            selected.append(k)
            latest = k
            remaining -= 1
    selected.append(oracle.last)
    if remaining != 0 or len(selected) != budget + 2:
        raise RuntimeError("Controller failed exact-budget feasibility.")
    return ReplayResult(
        tuple(selected),
        schedule_cost(artifact.costs, selected),
        int(budget),
        tuple(decisions),
    )


def replay_oracle(artifact: CostArtifact, budget: int) -> ReplayResult:
    oracle = CounterfactualOracle(artifact.costs)

    def predictor(i: int, k: int, b: int) -> tuple[float, float]:
        advantage = oracle.advantage(i, k, b)
        return advantage, float(advantage >= 0.0)

    return replay_policy(artifact, budget, predictor)


def uniform_schedule(artifact: CostArtifact, budget: int) -> ScheduleResult:
    last = artifact.candidate_grid.last
    targets = np.linspace(0, last, budget + 2)[1:-1]
    available = list(range(1, last))
    selected: list[int] = []
    for target in targets:
        choice = min(
            (candidate for candidate in available if candidate not in selected),
            key=lambda value: (abs(value - target), value),
        )
        selected.append(choice)
    schedule = (0, *sorted(selected), last)
    return ScheduleResult(schedule, schedule_cost(artifact.costs, schedule), budget)


def random_schedule(
    artifact: CostArtifact,
    budget: int,
    seed: int,
    attempts: int = 1000,
) -> ScheduleResult:
    """Random exact-budget schedule under the same feasibility constraints.

    The old implementation sampled arbitrary combinations and rejected
    infeasible ones. With a tight max-gap cost graph, feasible combinations are
    sparse, so rejection sampling can fail even though valid schedules exist.
    This version samples random actions while consulting the Bellman feasibility
    oracle at each state, so it always respects exact budget and segment gaps.
    """
    rng = np.random.default_rng(seed)
    oracle = CounterfactualOracle(artifact.costs)
    latest, remaining = 0, int(budget)
    selected = [0]
    for k in range(1, oracle.last):
        can_skip, can_capture = oracle.feasible_actions(latest, k, remaining)
        if not can_skip and not can_capture:
            raise RuntimeError(f"No feasible random action at {(latest, k, remaining)}.")
        if can_capture and not can_skip:
            action = 1
        elif can_skip and not can_capture:
            action = 0
        else:
            action = int(rng.random() < 0.5)
        if action:
            selected.append(k)
            latest = k
            remaining -= 1
    selected.append(oracle.last)
    schedule = tuple(selected)
    value = schedule_cost(artifact.costs, schedule)
    if remaining != 0 or len(schedule) != int(budget) + 2 or not np.isfinite(value):
        raise RuntimeError(f"Random policy produced an infeasible schedule: {schedule}.")
    return ScheduleResult(schedule, value, int(budget))


def threshold_heuristic_replay(
    sequence: DenseSequence,
    artifact: CostArtifact,
    budget: int,
    feature_name: str,
    threshold: float,
    *,
    higher_is_capture: bool = True,
    extractor: CausalFeatureExtractor | None = None,
) -> ReplayResult:
    extractor = extractor or CausalFeatureExtractor()
    try:
        feature_index = extractor.feature_names.index(feature_name)
    except ValueError as error:
        raise ValueError(f"Unknown feature {feature_name!r}.") from error

    def predictor(i: int, k: int, b: int) -> tuple[float, float]:
        value = float(
            extractor.extract(sequence, artifact.candidate_grid, i, k, b)[feature_index]
        )
        score = value - threshold if higher_is_capture else threshold - value
        return score, float(score >= 0.0)

    return replay_policy(artifact, budget, predictor)
