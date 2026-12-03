from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np


@dataclass(frozen=True)
class EventSlice:
    x: np.ndarray
    y: np.ndarray
    t: np.ndarray
    p: np.ndarray
    t0: float
    t1: float
    height: int
    width: int

    @property
    def duration(self) -> float:
        return max(float(self.t1 - self.t0), 1e-12)


class DenseSequence(Protocol):
    sequence_id: str
    path: Path
    num_frames: int
    height: int
    width: int
    timestamps: np.ndarray

    def read_frame(self, index: int) -> np.ndarray:
        """Return one normalized intensity frame with shape [1,H,W]."""

    def read_frames(self, start: int, end: int) -> np.ndarray:
        """Return inclusive normalized frames with shape [T,1,H,W]."""

    def read_events(self, start: int, end: int) -> EventSlice:
        """Return events between frame indices start and end."""


@dataclass
class CandidateGrid:
    frame_indices: np.ndarray
    timestamps: np.ndarray

    def __post_init__(self) -> None:
        self.frame_indices = np.asarray(self.frame_indices, dtype=np.int64)
        self.timestamps = np.asarray(self.timestamps, dtype=np.float64)
        if self.frame_indices.ndim != 1 or len(self.frame_indices) < 2:
            raise ValueError("Candidate grid requires at least two indices.")
        if len(self.frame_indices) != len(self.timestamps):
            raise ValueError("Candidate indices and timestamps must have equal length.")
        if np.any(np.diff(self.frame_indices) <= 0):
            raise ValueError("Candidate indices must be strictly increasing.")

    @property
    def last(self) -> int:
        return len(self.frame_indices) - 1


@dataclass
class CostArtifact:
    sequence_id: str
    candidate_grid: CandidateGrid
    costs: np.ndarray
    frame_counts: np.ndarray
    metrics: dict[str, np.ndarray] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        n = len(self.candidate_grid.frame_indices)
        expected = (n, n)
        if self.costs.shape != expected or self.frame_counts.shape != expected:
            raise ValueError(f"Expected cost matrices of shape {expected}.")
        lower = np.tril(np.ones((n, n), dtype=bool), k=-1)
        if np.any(np.isfinite(self.costs[lower])):
            raise ValueError("Only forward intervals may have finite cost.")
        for name, matrix in self.metrics.items():
            if matrix.shape != expected:
                raise ValueError(f"Metric {name!r} has shape {matrix.shape}, expected {expected}.")


@dataclass
class FeatureRow:
    sequence_id: str
    i: int
    k: int
    b: int
    features: np.ndarray
    advantage: float
    q_skip: float
    q_capture: float
    optimal_action: int
