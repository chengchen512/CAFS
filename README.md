# CAFS: Anonymous Core Implementation

This archive is an anonymized source snapshot accompanying a paper under double-blind review. It exposes the core method components needed to inspect the algorithmic design:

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

## Anonymous-review notice

No author names, affiliations, e-mail addresses, machine-specific locations, server addresses, dataset locations, or repository history are included. This snapshot is provided solely for anonymous scholarly review. See `NOTICE.md` for use restrictions and `MANIFEST.md` for the disclosure boundary.
