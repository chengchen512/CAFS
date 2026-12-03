from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .types import CandidateGrid, DenseSequence, EventSlice


FEATURE_NAMES = [
    "anchor_mean",
    "anchor_std",
    "anchor_dark_fraction",
    "event_log_density",
    "event_spatial_coverage",
    "event_positive_fraction",
    "event_polarity_imbalance",
    "event_temporal_mean",
    "event_temporal_std",
    "event_late_fraction",
    "event_peak_fraction",
    "reliability_mean",
    "reliability_std",
    "reliability_q10",
    "observability_mean",
    "motion_proxy",
    "risk_mean",
    "risk_max",
    "anchor_age",
    "budget_fraction",
    "remaining_fraction",
    "gap_fraction",
]


@dataclass
class CausalFeatureExtractor:
    dark_threshold: float = 0.15
    hot_pixel_quantile: float = 0.99

    @property
    def feature_names(self) -> list[str]:
        return list(FEATURE_NAMES)

    def extract(
        self,
        sequence: DenseSequence,
        grid: CandidateGrid,
        i: int,
        k: int,
        b: int,
    ) -> np.ndarray:
        if not 0 <= i < k < len(grid.frame_indices):
            raise ValueError(f"Invalid causal state {(i, k, b)}.")
        source_i = int(grid.frame_indices[i])
        source_k = int(grid.frame_indices[k])
        anchor = sequence.read_frame(source_i).astype(np.float64)
        events = sequence.read_events(source_i, source_k)
        event_stats = self._event_stats(events)
        last = grid.last
        age_scale = max(float(grid.timestamps[-1] - grid.timestamps[0]), 1e-12)
        anchor_age = float(grid.timestamps[k] - grid.timestamps[i]) / age_scale
        remaining = last - k
        feature = np.asarray(
            [
                float(anchor.mean()),
                float(anchor.std()),
                float((anchor < self.dark_threshold).mean()),
                *event_stats,
                anchor_age,
                float(b) / max(remaining, 1),
                float(remaining) / max(last - 1, 1),
                float(k - i) / max(last, 1),
            ],
            dtype=np.float32,
        )
        if len(feature) != len(FEATURE_NAMES):
            raise RuntimeError(f"Feature length {len(feature)} != {len(FEATURE_NAMES)}.")
        return feature

    def _event_stats(self, events: EventSlice) -> list[float]:
        pixels = max(events.height * events.width, 1)
        count = len(events.x)
        if count == 0:
            return [0.0] * 15
        x = np.asarray(events.x, dtype=np.int64)
        y = np.asarray(events.y, dtype=np.int64)
        p = np.where(np.asarray(events.p) > 0, 1.0, -1.0)
        normalized_t = np.clip(
            (np.asarray(events.t, dtype=np.float64) - events.t0) / events.duration,
            0.0,
            1.0,
        )
        flat = np.clip(y, 0, events.height - 1) * events.width + np.clip(
            x, 0, events.width - 1
        )
        counts = np.bincount(flat, minlength=pixels).astype(np.float64)
        active = counts[counts > 0]
        spatial_coverage = float(len(active) / pixels)
        peak = max(float(np.quantile(active, self.hot_pixel_quantile)), 1.0)
        activity = np.log1p(active) / np.log1p(peak + 1.0)
        reliability = np.clip(activity * np.exp(-np.maximum(active - peak, 0.0) / peak), 0, 1)
        reliability_map = np.zeros(pixels, dtype=np.float64)
        reliability_map[counts > 0] = reliability
        observability = np.exp(-counts / peak)
        event_density = np.log1p(count / pixels)
        positive_fraction = float((p > 0).mean())
        polarity_imbalance = abs(2.0 * positive_fraction - 1.0)
        temporal_hist, _ = np.histogram(normalized_t, bins=4, range=(0.0, 1.0))
        late_fraction = float(temporal_hist[-1] / max(temporal_hist.sum(), 1))
        peak_fraction = float(counts.max(initial=0.0) / max(count, 1))
        motion_proxy = float(np.mean(np.minimum(counts, peak)) / max(peak, 1.0))
        risk_map = (1.0 - reliability_map) * (1.0 - observability)
        return [
            float(event_density),
            spatial_coverage,
            positive_fraction,
            polarity_imbalance,
            float(normalized_t.mean()),
            float(normalized_t.std()),
            late_fraction,
            peak_fraction,
            float(reliability.mean()),
            float(reliability.std()),
            float(np.quantile(reliability, 0.10)),
            float(observability.mean()),
            motion_proxy,
            float(risk_map.mean()),
            float(risk_map.max(initial=0.0)),
        ]

