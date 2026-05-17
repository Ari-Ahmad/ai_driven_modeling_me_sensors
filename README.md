# AI-Driven Modeling of Modulated Magnetoelectric Magnetic Field Sensors

*Code, data, and trained-model recipes accompanying the paper.*

The repository bundles three task-specific artificial neural network (ANN)
surrogate models for a modulated magnetoelectric (ΔE-effect) magnetic field
sensor:

- **Admittance surrogate** -- predicts magnitude `|Y|` and phase `φ`
  from the operating point `(u_ex, B0, f)`.
- **Signal-amplitude surrogate** -- predicts the demodulated signal
  amplitude `Â` at the test-field frequency.
- **Noise-spectral-density surrogate** -- predicts the demodulated
  output noise spectral density across the relevant band.

On top of the surrogates, the repository provides:

- the limit-of-detection (LOD) estimator and its contour/mask plotter;
- three application scenarios -- global optimum, constrained LOD, and
  Pareto front via NSGA-II;
- the data-reduction learning-curve study.

## Install

The package targets Python ≥ 3.10. TensorFlow and PyTorch are both runtime
dependencies (Keras for the admittance and signal surrogates, PyTorch for
the noise surrogate and LOD estimator).

```bash
git clone https://github.com/Ari-Ahmad/ai_driven_modeling_me_sensors.git
cd ai_driven_modeling_me_sensors
python -m pip install -e .
```

## Quickstart

Every training script accepts `--config <yaml>` and repeatable
`--override KEY=VALUE` flags on top of the argparse surface (precedence:
explicit CLI > `--override` > `--config` > argparse default).

Each surrogate has a YAML preset under `configs/` that reproduces the
paper configuration.

```bash
# Run the full pipeline in one command -- trains every surrogate,
# emits every plot, runs the LOD analyses and the three applications.
# See docs/REPRODUCIBILITY.md for the per-stage breakdown.
python scripts/rebuild_all.py

# Or invoke individual stages directly:

# Train the three surrogates with the paper's default hyperparameters.
python -m me_sensor.admittance.train --config configs/admittance/default.yaml
python -m me_sensor.signal.train     --config configs/signal/default.yaml
python -m me_sensor.noise.train      --config configs/noise/default.yaml

# Run the data-reduction learning-curve study (admittance + signal + noise).
python -m me_sensor.studies.learning_curve

# LOD contour + global optimum.
python -m me_sensor.lod.plot              --config configs/lod/default.yaml
python -m me_sensor.applications.global_opt --config configs/lod/default.yaml

# Constrained LOD and Pareto front.
python -m me_sensor.applications.constrained
python -m me_sensor.applications.pareto_nsga2
```

After `pip install -e .`, console entry points are also available:
`me-sensor-lod-plot`, `me-sensor-app1-global-optimum`, `me-sensor-app2-constrained`,
`me-sensor-app3-pareto`, and `me-sensor-learning-curve`.

For the end-to-end command sequence (fresh clone to full pipeline) see
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## Repository map

```
src/me_sensor/      importable package
  admittance/       Keras surrogate for |Y|, φ
  signal/           Keras surrogate for Â
  noise/            PyTorch NSD / 1/f surrogate
  lod/              LOD estimator + plotter
  applications/     optimisation scenarios
  studies/          cross-surrogate learning curve
  common/           shared IO, config loader, seeding

configs/            YAML presets: one per surrogate + learning-curve studies
data/               training CSV tables and the measurement MAT archive
scripts/            thin file-based wrappers + rebuild_all orchestrator
docs/               reproduction procedure
```

## Data availability

All training tables are tracked directly in `data/` with SHA-256 hashes
pinned in [`data/README.md`](data/README.md):

- `data/admittance_curves.csv` -- 495 operating points × 401 frequencies
  for the admittance surrogate.
- `data/fit_1overf_curves.csv` -- fitted 1/f parameters for the noise
  surrogate.
- `data/signal_training_data.csv` -- 75-point signal-amplitude grid.

Trained model checkpoints are not distributed with the repository;
they are regenerated locally from the training scripts. Clone,
`pip install -e .`, then run the commands in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md); checkpoints and
figures are written under `outputs/`.

## Citation

Machine-readable citation metadata lives in [`CITATION.cff`](CITATION.cff).

```
Ahmad, A. A., Spetzler, E., Wiegand, P., Ziegler, M., Rieger, R., McCord, J.,
and Spetzler, B. (2026). AI-Driven Modeling of Modulated Magnetoelectric
Magnetic Field Sensors. [DOI to be assigned on publication]
```

## License

Released under the MIT License. See [LICENSE](LICENSE) for the full text.
