# CAFS: Counterfactual Anchor Frame Scheduling for Budget-Constrained Event-Frame Reconstruction

Wentao Wu, Qingchuan Li, Cheng Chen, Peng Guo

This repository provides the core implementation for the AAAI 2027 paper.

- causal state-feature construction;
- counterfactual value and exact-budget oracle computations;
- feasibility-preserving scheduling policy;
- the lightweight scheduler network and runtime interface;
- budget-adaptive scheduler dispatch.

The release intentionally excludes dataset adapters, pretrained reconstruction backbones, checkpoints, data, experiment orchestration, server launchers, evaluation pipelines, logs, and figure-generation code. Consequently, it is not an end-to-end reproduction package and does not reproduce the paper tables directly.

## Environment

- Python 3.10 or newer
- NumPy 1.24 or newer
- PyTorch 2.1 or newer

For source inspection or import-level use, install the package with:

```bash
python -m pip install -e .
```

## Code map

- `cafs.features`: causal observation features available at each scheduling decision.
- `cafs.oracle`: exact scheduling, counterfactual advantage, and feasibility checks.
- `cafs.policy`: exact-budget policy replay and baseline schedulers.
- `cafs.scheduler.model`: scheduler architecture, checkpoint runtime, and budget-adaptive dispatch.
- `cafs.types`: data contracts used by the released modules.

## Supplementary materials

[Download the camera-ready supplementary materials (PDF)](CAFS_AAAI2027_Supplementary_Materials.pdf).

See the [release manifest](MANIFEST.md) for the scope of the release and the [copyright notice](NOTICE.md) for usage terms.
