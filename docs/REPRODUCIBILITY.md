# Reproducing the results

Command sequence to run the full pipeline -- from training the three
surrogates to the LOD contour and optimisation applications -- from a
fresh clone. Intermediate outputs land under `outputs/`.

## 0. Prerequisites

- Python >= 3.10 (Linux, macOS, or Windows).
- The CSV tables in [`data/`](../data) -- no external data archive is
  required.
- TensorFlow (admittance, signal) and PyTorch (noise, LOD). Both are
  pulled in by the install step below.

```bash
git clone https://github.com/Ari-Ahmad/ai_driven_modeling_me_sensors.git
cd ai_driven_modeling_me_sensors
python -m pip install -e .
```

For a bit-for-bit reproducible environment matching the paper run,
use the pinned lock file instead:

```bash
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

`requirements.txt` records the exact versions of every direct
and transitive dependency installed when the figures and metrics in
the manuscript were generated.

Verify the install:

```bash
python -m me_sensor.lod.plot --help
```

## 1. Reproduce everything in one command

If you just want every figure, table and JSON from a fresh clone,
the orchestrator runs each stage sequentially:

```bash
python scripts/rebuild_all.py
```

This will:

1. train the three surrogates (admittance, signal, noise);
2. emit the per-surrogate evaluation plots and tables;
3. compute the LOD contour and the measurement-vs-prediction
   comparison plots;
4. run the three optimisation applications (global optimum,
   constrained LOD, NSGA-II Pareto front);
5. run the cross-surrogate data-reduction learning-curve study.

The learning-curve stages retrain each surrogate multiple times and
dominate the runtime -- skip them on a workstation without a GPU via
`--skip learning_study learning_study_analyze`.

Each stage is launched as `python -m me_sensor.<module>` so the
orchestrator itself loads no ML framework. A failing stage aborts the
run with that stage's exit code.

The orchestrator starts from the training CSVs in `data/` and the
measurement archive `data/experimental/exp_data.mat`. The raw-to-CSV
noise preprocessing (`me_sensor.noise.preprocess`) is not part of it:
`data/fit_1overf_curves.csv` is the shipped artefact that
preprocessing would produce. Run preprocessing directly against
`data/experimental/exp_data.mat` if you want to regenerate that CSV.

Flags:

- `--only STAGE[,STAGE...]` -- run a subset of stages.
- `--skip STAGE[,STAGE...]` -- skip a subset.

Stage names (in execution order):
`noise_train`, `signal_train`, `admittance_train`, `noise_plot`,
`signal_plot`, `admittance_plot`, `lod_plot`, `lod_measurement_error`,
`lod_measurement_vs_prediction`, `lod_single_bias_plots`,
`lod_analyze_all_ops`, `lod_analyze_test_preds`, `app1_global`,
`app2_constrained`, `app3_pareto`, `learning_study`,
`learning_study_analyze`.

The remaining sections walk through the same pipeline stage by stage
if you want to inspect, repeat, or adapt individual steps.

## 2. Configuration

Every CLI accepts `--config <yaml>` and repeatable `--override KEY=VALUE`
flags. Resolution order:

    explicit CLI flag  >  --override  >  --config file  >  argparse default

Presets in `configs/`:

```
configs/admittance/default.yaml            admittance surrogate
configs/signal/default.yaml                signal surrogate
configs/noise/default.yaml                 NSD surrogate
configs/lod/default.yaml                   LOD estimator + plot
configs/studies/datareduction_{admittance,signal,noise}.yaml
                                           learning curves
```

## 3. Train the three surrogates

The three surrogates are independent and can be trained in any order.
Outputs land under `outputs/admittance/`, `outputs/signal/runs/`, and
`outputs/noise/` respectively.

```bash
python -m me_sensor.admittance.train --config configs/admittance/default.yaml
python -m me_sensor.signal.train     --config configs/signal/default.yaml
python -m me_sensor.noise.train      --config configs/noise/default.yaml
```

Each run writes a `config.json` and `versions.json` next to its
artefacts, so the exact configuration of a given checkpoint is
recoverable after the fact.

Shorten any schedule for a quick sanity check via `--override`:

```bash
python -m me_sensor.signal.train \
    --config configs/signal/default.yaml \
    --override epochs=20 --override earlystop_patience=5
```

## 4. Per-surrogate evaluation plots

Each surrogate ships with a ``plot_all`` orchestrator that consumes a
training run directory and produces the per-surrogate evaluation
figures + tables:

```bash
python -m me_sensor.admittance.plot_all --run-dir outputs/admittance/checkpoints/<ts>
python -m me_sensor.signal.plot_all     --run-dir outputs/signal/checkpoints/<ts>
python -m me_sensor.noise.plot_all      --run-dir outputs/noise/checkpoints/<ts>
```

What each one emits:

- **admittance** -- parity, nRMSE distribution, representative ``|Y|(f)``
  and ``phi(f)`` curve overlays, loss curve.
- **signal** -- parity, sorted error, nRMSE heatmap, ``A(B0, u_ex)``
  contour, example curves at fixed ``u_ex``, loss curve.
- **noise** -- parity, sorted nRMSE, nRMSE heatmap, NSD contour at a
  chosen frequency, example curves at selected percentile bands,
  worst-curve grid, loss curve.

All three orchestrators auto-discover the latest run when ``--run-dir``
is omitted.

## 5. Data-reduction study

```bash
python -m me_sensor.studies.learning_curve
```

Invokes `me_sensor.{admittance,signal,noise}.learning_curve` with the
three `configs/studies/datareduction_*.yaml` presets (10 repeats x 5
training fractions each). The surrogates run in separate subprocesses
so TensorFlow and PyTorch do not load into the same interpreter.

Dry run (print child commands without executing):

```bash
python -m me_sensor.studies.learning_curve --dry-run
```

Single panel:

```bash
python -m me_sensor.studies.learning_curve --surrogate noise
```

## 6. LOD contour and optimum

```bash
python -m me_sensor.lod.plot --config configs/lod/default.yaml
```

Produces the LOD contour over the `(u_ex, B0)` plane and annotates the
minimum. The estimator uses `scipy.optimize.differential_evolution`
with an `L-BFGS-B` polish (see `me_sensor.lod.estimator`).

### 6b. LOD measurement vs prediction

Two companion scripts compare the measured LOD (with Taylor-propagated
sigma) against the ANN prediction at the same operating points. Both consume
the raw measurement archive [`data/experimental/exp_data.mat`](../data/experimental)
and write under `outputs/lod/`:

```bash
# Measurement-only diagnostic: raw LOD_5Hz repeats + mean +/- sigma per variant.
python -m me_sensor.lod.plot_vs_voltage_error

# Point-wise measurement vs ANN prediction, one panel per static bias field.
python -m me_sensor.lod.plot_vs_uex_all_bias

# Per-bias single-panel figures (Illustrator-friendly), one file per variant.
python -m me_sensor.lod.plot_vs_uex_single_bias

# Run both surrogates directly over every (bias, voltage) point in the MAT
# file and emit sigma / log-log parity / z-score plots plus metrics JSON.
python -m me_sensor.lod.analyze_all_operating_points

# Join cached signal/noise test_predictions CSVs against the measurement
# MAT to build a point-wise LOD comparison table + metrics.
python -m me_sensor.lod.analyze_from_test_predictions
```

The Taylor formula (including the Signal-NSD covariance term) and the
MAT loader are centralised in `me_sensor.lod.measurement`, so every
script above produces bit-identical sigma values.

## 7. Optimisation applications

```bash
# Global optimum over the full box constraint.
python -m me_sensor.applications.global_opt --config configs/lod/default.yaml

# Constrained LOD optimum with |signal| >= threshold.
python -m me_sensor.applications.constrained

# Pareto front (NSGA-II, LOD vs. |signal|).
python -m me_sensor.applications.pareto_nsga2
```

All three applications accept `--config` / `--override` with the same
precedence rule.

## 8. Seeding and determinism

All YAML presets pin `seed: 42`. What the seed drives differs by
pipeline:

- **Noise / LOD (PyTorch).** `me_sensor.noise.train` calls
  `torch.use_deterministic_algorithms(True)` and sets
  `torch.backends.cudnn.deterministic = True` when
  `deterministic: true` is set in the config (the default in
  `configs/noise/default.yaml`).
- **Admittance and signal (TensorFlow/Keras).** The trainers call
  `tf.random.set_seed(seed)`. They do not enable TensorFlow's global
  determinism flag, so CUDA non-determinism in cuDNN and elementwise
  reductions is not suppressed.
- **LOD optimiser.** `differential_evolution` is invoked with a
  fixed `de_seed` (`configs/lod/default.yaml`).

Run-to-run numerical drift on the Keras surrogates is therefore
expected on GPU; CPU runs are closer to stable but not guaranteed
bit-identical.

## 9. Troubleshooting

- Import or wiring failures: try `python -m me_sensor.lod.plot --help`.
  A clean usage printout confirms the `--config` / `--override` chain
  is intact.
- Data-file hash mismatch: pinned SHA-256 values in
  [`data/README.md`](../data/README.md).
- Divergent numerical results: attach the `config.json` and
  `versions.json` from the run directory -- together they capture every
  reproducibility input.
