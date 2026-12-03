# Disclosure Manifest

## Included

- Core counterfactual oracle and exact-budget scheduling logic.
- Causal feature extractor.
- Scheduling policy replay logic.
- Scheduler model and runtime abstractions.
- Minimal dependency and model-structure metadata.

## Intentionally omitted

- Dataset files and dataset-specific loaders.
- Reconstruction backbone implementation and adapter code.
- Pretrained weights and learned scheduler checkpoints.
- Full training, validation, rollout-selection, and evaluation orchestration.
- Server-specific entry points, environment scripts, and configuration locations.
- Experimental outputs, logs, metric tables, and intermediate artifacts.
- All plotting, visualization, and figure-generation programs.
- Version-control metadata and author-identifying information.

This is a core implementation snapshot, not an artifact-evaluation or full reproducibility package.
