from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch import nn


class AdvantageMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = int(input_dim)
        for width in hidden_dims:
            layers.extend(
                [
                    nn.Linear(current, int(width)),
                    nn.LayerNorm(int(width)),
                    nn.SiLU(),
                    nn.Dropout(float(dropout)),
                ]
            )
            current = int(width)
        self.encoder = nn.Sequential(*layers)
        self.advantage_head = nn.Linear(current, 1)
        self.calibration_head = nn.Linear(current, 1)

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encoder(features)
        return (
            self.advantage_head(hidden).squeeze(-1),
            self.calibration_head(hidden).squeeze(-1),
        )


@dataclass
class Normalization:
    feature_mean: list[float]
    feature_std: list[float]
    target_mean: float
    target_std: float


class SchedulerRuntime:
    def __init__(
        self,
        model: AdvantageMLP,
        normalization: Normalization,
        feature_names: list[str],
        device: str | torch.device = "cpu",
        *,
        decision_score: str = "advantage",
        hybrid_logit_weight: float = 1.0,
        hybrid_advantage_weight: float = 1.0,
        score_thresholds: dict[int | str, float] | None = None,
        default_score_threshold: float = 0.0,
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.normalization = normalization
        self.feature_names = feature_names
        self.decision_score = str(decision_score)
        self.hybrid_logit_weight = float(hybrid_logit_weight)
        self.hybrid_advantage_weight = float(hybrid_advantage_weight)
        self.score_thresholds = {
            int(key): float(value)
            for key, value in (score_thresholds or {}).items()
        }
        self.default_score_threshold = float(default_score_threshold)
        self._mean = torch.tensor(normalization.feature_mean, device=self.device)
        self._std = torch.tensor(normalization.feature_std, device=self.device)

    @torch.inference_mode()
    def predict(self, features: np.ndarray) -> tuple[float, float]:
        value = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if value.ndim == 1:
            value = value[None]
        normalized = (value - self._mean) / self._std
        advantage_normalized, logit = self.model(normalized)
        advantage = (
            advantage_normalized * self.normalization.target_std
            + self.normalization.target_mean
        )
        probability = torch.sigmoid(logit)
        score = self._decision_score(advantage, advantage_normalized, logit, probability)
        return float(score[0].cpu()), float(probability[0].cpu())

    @torch.inference_mode()
    def predict_many(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        if value.ndim == 1:
            value = value[None]
        normalized = (value - self._mean) / self._std
        advantage_normalized, logit = self.model(normalized)
        advantage = (
            advantage_normalized * self.normalization.target_std
            + self.normalization.target_mean
        )
        probability = torch.sigmoid(logit)
        score = self._decision_score(advantage, advantage_normalized, logit, probability)
        return (
            score.detach().cpu().numpy().astype(np.float64),
            probability.detach().cpu().numpy().astype(np.float64),
        )

    def threshold_for_budget(self, budget: int) -> float:
        return self.score_thresholds.get(int(budget), self.default_score_threshold)

    def _decision_score(
        self,
        advantage: torch.Tensor,
        advantage_normalized: torch.Tensor,
        logit: torch.Tensor,
        probability: torch.Tensor,
    ) -> torch.Tensor:
        mode = self.decision_score.lower()
        if mode in {"advantage", "regression"}:
            score = advantage
        elif mode in {"logit", "classification", "calibration"}:
            score = logit
        elif mode == "probability":
            score = probability - 0.5
        elif mode == "hybrid":
            score = (
                self.hybrid_advantage_weight * advantage_normalized
                + self.hybrid_logit_weight * logit
            )
        else:
            raise ValueError(
                f"Unknown scheduler decision_score={self.decision_score!r}; "
                "use advantage, logit, probability, or hybrid."
            )
        return score

    @classmethod
    def load(
        cls,
        checkpoint_path: str | Path,
        device: str | torch.device = "cpu",
        *,
        decision_score: str | None = None,
        hybrid_logit_weight: float | None = None,
        hybrid_advantage_weight: float | None = None,
        score_thresholds: dict[int | str, float] | None = None,
        default_score_threshold: float | None = None,
    ) -> "SchedulerRuntime":
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        model = AdvantageMLP(**checkpoint["model_config"])
        model.load_state_dict(checkpoint["model"], strict=True)
        normalization = Normalization(**checkpoint["normalization"])
        metadata = checkpoint.get("metadata", {})
        config = metadata.get("config", {}) if isinstance(metadata, dict) else {}
        stored_thresholds = {}
        if isinstance(metadata, dict):
            stored_thresholds = (
                metadata.get("score_thresholds")
                or metadata.get("rollout_selection", {}).get("score_thresholds")
                or {}
            )
        if not stored_thresholds and isinstance(config, dict):
            stored_thresholds = config.get("score_thresholds", {})
        return cls(
            model,
            normalization,
            list(checkpoint["feature_names"]),
            device=device,
            decision_score=decision_score
            or config.get("decision_score", "advantage"),
            hybrid_logit_weight=float(
                hybrid_logit_weight
                if hybrid_logit_weight is not None
                else config.get("hybrid_logit_weight", 1.0)
            ),
            hybrid_advantage_weight=float(
                hybrid_advantage_weight
                if hybrid_advantage_weight is not None
                else config.get("hybrid_advantage_weight", 1.0)
            ),
            score_thresholds=(
                score_thresholds
                if score_thresholds is not None
                else stored_thresholds
            ),
            default_score_threshold=(
                default_score_threshold
                if default_score_threshold is not None
                else float(config.get("default_score_threshold", 0.0))
            ),
        )


class BudgetAdaptiveSchedulerRuntime:
    """Dispatch each acquisition budget to a configured frozen scheduler.

    The wrapper preserves a common runtime interface while allowing different
    budget regimes to use independently calibrated scheduler checkpoints.
    """

    def __init__(
        self,
        members: dict[int, SchedulerRuntime],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        if not members:
            raise ValueError("BudgetAdaptiveSchedulerRuntime needs at least one member.")
        self.members = {int(key): value for key, value in members.items()}
        first = next(iter(self.members.values()))
        self.feature_names = first.feature_names
        for budget, runtime in self.members.items():
            if runtime.feature_names != self.feature_names:
                raise ValueError(
                    f"Budget {budget} scheduler uses a different feature schema."
                )
        self.metadata = metadata or {}
        self.decision_score = "budget_adaptive"

    def runtime_for_budget(self, budget: int) -> SchedulerRuntime:
        budget = int(budget)
        if budget in self.members:
            return self.members[budget]
        available = sorted(self.members)
        raise KeyError(
            f"No scheduler configured for budget={budget}. "
            f"Available budgets: {available}."
        )

    def decision_score_for_budget(self, budget: int) -> str:
        return self.runtime_for_budget(budget).decision_score

    def threshold_for_budget(self, budget: int) -> float:
        return self.runtime_for_budget(budget).threshold_for_budget(budget)

    def predict(self, features: np.ndarray) -> tuple[float, float]:
        raise RuntimeError(
            "BudgetAdaptiveSchedulerRuntime.predict requires a budget. "
            "Use policy.replay_scheduler, which dispatches by budget."
        )

    @classmethod
    def load(
        cls,
        manifest_path: str | Path,
        device: str | torch.device = "cpu",
    ) -> "BudgetAdaptiveSchedulerRuntime":
        manifest_path = Path(manifest_path)
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
        if data.get("type") != "budget_adaptive_cafs":
            raise ValueError(f"Invalid budget-adaptive manifest: {manifest_path}")
        budgets = data.get("budgets", {})
        if not isinstance(budgets, dict) or not budgets:
            raise ValueError(f"Manifest has no budgets: {manifest_path}")
        members: dict[int, SchedulerRuntime] = {}
        for budget_text, spec in budgets.items():
            if not isinstance(spec, dict):
                raise TypeError(f"Budget spec must be a mapping: {budget_text}")
            budget = int(budget_text)
            checkpoint = Path(str(spec["checkpoint"]))
            if not checkpoint.is_absolute():
                checkpoint = (manifest_path.parent / checkpoint).resolve()
            threshold = float(spec.get("score_threshold", 0.0))
            members[budget] = SchedulerRuntime.load(
                checkpoint,
                device=device,
                decision_score=str(spec.get("decision_score", "logit")),
                hybrid_logit_weight=float(spec.get("hybrid_logit_weight", 1.0)),
                hybrid_advantage_weight=float(
                    spec.get("hybrid_advantage_weight", 0.25)
                ),
                score_thresholds={budget: threshold},
                default_score_threshold=threshold,
            )
        return cls(members, metadata=data)


def load_scheduler_runtime(
    checkpoint_path: str | Path,
    device: str | torch.device = "cpu",
    *,
    decision_score: str | None = None,
    hybrid_logit_weight: float | None = None,
    hybrid_advantage_weight: float | None = None,
) -> SchedulerRuntime | BudgetAdaptiveSchedulerRuntime:
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.suffix.lower() == ".json":
        return BudgetAdaptiveSchedulerRuntime.load(checkpoint_path, device=device)
    return SchedulerRuntime.load(
        checkpoint_path,
        device=device,
        decision_score=decision_score,
        hybrid_logit_weight=hybrid_logit_weight,
        hybrid_advantage_weight=hybrid_advantage_weight,
    )


def save_scheduler_checkpoint(
    path: str | Path,
    model: AdvantageMLP,
    model_config: dict[str, Any],
    normalization: Normalization,
    feature_names: list[str],
    history: list[dict[str, float]],
    metadata: dict[str, Any],
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "model_config": model_config,
            "normalization": asdict(normalization),
            "feature_names": feature_names,
            "history": history,
            "metadata": metadata,
        },
        path,
    )
