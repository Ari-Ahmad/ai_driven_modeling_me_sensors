# configs/

YAML presets for training, LOD estimation, and the data-reduction
study. Each file is a complete, self-contained specification of a run.

## Layout

```
configs/
├── admittance/default.yaml       admittance model (paper configuration)
├── signal/default.yaml           signal model
├── noise/default.yaml            NSD model
├── lod/default.yaml              LOD grid and plot defaults
└── studies/
    ├── datareduction_admittance.yaml
    ├── datareduction_signal.yaml
    └── datareduction_noise.yaml
```

## What a config fixes

- Dataset path and train/validation/test split.
- Model architecture (hidden layers, units, activation).
- Optimiser, learning-rate schedule, loss, regularisation.
- Early-stopping rules.
- Seed.
- Output directory layout.

## CLI interaction

Every CLI accepts `--config <path>` and repeatable `--override KEY=VALUE`
flags. Resolution order (highest wins):

    explicit CLI flag  >  --override  >  --config file  >  argparse default

A YAML file sets the baseline, `--override` patches individual keys
for a one-off experiment, and an explicit CLI flag always wins if both
a `--config` value and the flag are given.

Argparse defaults match the YAML presets in this directory, so every
module can also be run without any `--config` flag and will use the
paper configuration.
