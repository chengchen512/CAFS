from __future__ import annotations

import functools
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class ScheduleResult:
    schedule: tuple[int, ...]
    cost: float
    budget: int


def _clean_costs(costs: np.ndarray) -> np.ndarray:
    value = np.asarray(costs, dtype=np.float64).copy()
    if value.ndim != 2 or value.shape[0] != value.shape[1]:
        raise ValueError("Costs must be a square matrix.")
    value[~np.isfinite(value)] = np.inf
    return value


def exact_schedule(costs: np.ndarray, budget: int) -> ScheduleResult:
    """Exact DP schedule with `budget` interior anchors."""

    costs = _clean_costs(costs)
    node_count = costs.shape[0]
    last = node_count - 1
    budget = int(budget)
    if budget < 0 or budget > node_count - 2:
        raise ValueError(f"Budget {budget} invalid for {node_count} candidates.")
    segments = budget + 1
    dp = np.full((segments + 1, node_count), np.inf, dtype=np.float64)
    predecessor = np.full((segments + 1, node_count), -1, dtype=np.int64)
    dp[0, 0] = 0.0
    for r in range(1, segments + 1):
        for j in range(1, node_count):
            values = dp[r - 1, :j] + costs[:j, j]
            i = int(np.argmin(values))
            if np.isfinite(values[i]):
                dp[r, j] = values[i]
                predecessor[r, j] = i
    if not np.isfinite(dp[segments, last]):
        raise ValueError(
            f"No feasible schedule for budget={budget}; check max_gap and candidate count."
        )
    schedule = [last]
    node = last
    for r in range(segments, 0, -1):
        node = int(predecessor[r, node])
        if node < 0:
            raise RuntimeError("Broken DP predecessor chain.")
        schedule.append(node)
    schedule.reverse()
    if schedule[0] != 0 or len(schedule) != budget + 2:
        raise RuntimeError("DP returned a malformed exact-budget schedule.")
    return ScheduleResult(tuple(schedule), float(dp[segments, last]), budget)


class CounterfactualOracle:
    """Bellman oracle for state x=(last_anchor,current_candidate,budget_left)."""

    def __init__(self, costs: np.ndarray) -> None:
        self.costs = _clean_costs(costs)
        self.last = self.costs.shape[0] - 1

    @functools.lru_cache(maxsize=None)
    def value(self, i: int, k: int, b: int) -> float:
        i, k, b = int(i), int(k), int(b)
        if not (0 <= i < k <= self.last):
            return float("inf")
        if b < 0 or b > self.last - k:
            return float("inf")
        if k == self.last:
            return float(self.costs[i, self.last]) if b == 0 else float("inf")
        return min(self.q_skip(i, k, b), self.q_capture(i, k, b))

    def q_skip(self, i: int, k: int, b: int) -> float:
        if k >= self.last:
            return float("inf")
        return self.value(i, k + 1, b)

    def q_capture(self, i: int, k: int, b: int) -> float:
        if b <= 0 or k >= self.last or not np.isfinite(self.costs[i, k]):
            return float("inf")
        suffix = self.value(k, k + 1, b - 1)
        return float(self.costs[i, k] + suffix)

    def advantage(self, i: int, k: int, b: int) -> float:
        skip = self.q_skip(i, k, b)
        capture = self.q_capture(i, k, b)
        if not np.isfinite(skip) or not np.isfinite(capture):
            raise ValueError("Advantage requires two feasible actions.")
        return float(skip - capture)

    def feasible_actions(self, i: int, k: int, b: int) -> tuple[bool, bool]:
        return np.isfinite(self.q_skip(i, k, b)), np.isfinite(self.q_capture(i, k, b))

    def states_with_two_actions(self, budget: int | None = None) -> list[tuple[int, int, int]]:
        states = []
        budgets = range(self.last) if budget is None else range(int(budget) + 1)
        for i in range(self.last - 1):
            for k in range(i + 1, self.last):
                for b in budgets:
                    if b > self.last - k:
                        continue
                    skip, capture = self.feasible_actions(i, k, b)
                    if skip and capture:
                        states.append((i, k, b))
        return states

    def optimal_replay(self, budget: int) -> ScheduleResult:
        i, b = 0, int(budget)
        selected = [0]
        for k in range(1, self.last):
            can_skip, can_capture = self.feasible_actions(i, k, b)
            if not can_skip and not can_capture:
                raise RuntimeError(f"State {(i, k, b)} is infeasible.")
            capture = can_capture and (
                not can_skip or self.advantage(i, k, b) >= 0.0
            )
            if capture:
                selected.append(k)
                i, b = k, b - 1
        selected.append(self.last)
        cost = schedule_cost(self.costs, selected)
        return ScheduleResult(tuple(selected), cost, int(budget))


def schedule_cost(costs: np.ndarray, schedule: list[int] | tuple[int, ...]) -> float:
    return float(sum(costs[i, j] for i, j in zip(schedule[:-1], schedule[1:])))


def local_pilot_value(costs: np.ndarray, i: int, k: int, j: int) -> float:
    if not i < k < j:
        raise ValueError("Local split requires i < k < j.")
    return float(costs[i, j] - costs[i, k] - costs[k, j])


def global_attribution_values(costs: np.ndarray, budget: int) -> np.ndarray:
    """Forced-exclusion minus forced-inclusion exact-budget cost."""

    costs = _clean_costs(costs)
    last = costs.shape[0] - 1
    values = np.full(last + 1, np.nan, dtype=np.float64)
    if budget <= 0:
        return values
    for k in range(1, last):
        excluded = costs.copy()
        excluded[:k, k] = np.inf
        excluded[k, k + 1 :] = np.inf
        try:
            j_minus = exact_schedule(excluded, budget).cost
        except ValueError:
            j_minus = np.inf

        j_plus = np.inf
        for left_budget in range(budget):
            right_budget = budget - 1 - left_budget
            try:
                left = exact_schedule(costs[: k + 1, : k + 1], left_budget)
                right = exact_schedule(costs[k:, k:], right_budget)
            except ValueError:
                continue
            j_plus = min(j_plus, left.cost + right.cost)
        if np.isfinite(j_minus) and np.isfinite(j_plus):
            values[k] = j_minus - j_plus
    return values


def brute_force_schedule(costs: np.ndarray, budget: int) -> ScheduleResult:
    """Small-problem reference implementation used by tests."""

    costs = _clean_costs(costs)
    last = costs.shape[0] - 1
    best_schedule: tuple[int, ...] | None = None
    best_cost = np.inf
    for interior in combinations(range(1, last), budget):
        schedule = (0, *interior, last)
        value = schedule_cost(costs, schedule)
        if value < best_cost:
            best_cost = value
            best_schedule = schedule
    if best_schedule is None or not np.isfinite(best_cost):
        raise ValueError("No feasible brute-force schedule.")
    return ScheduleResult(best_schedule, float(best_cost), int(budget))

