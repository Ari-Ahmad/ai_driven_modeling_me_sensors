# scripts/

Thin command-line wrappers around functions in `src/me_sensor/`. The
implementation lives in the package; the scripts here exist for short
command names and to group the figure-producing entry points.

| Script                                | Produces                    | Delegates to                                      |
| ------------------------------------- | --------------------------- | ------------------------------------------------- |
| `lod_plot.py`                         | LOD minimum optimisation    | `me_sensor.lod.plot`                              |
| `app1_global_optimum.py`              | global LOD optimum          | `me_sensor.applications.global_opt`               |
| `app2_constrained.py`                 | constrained LOD optimum     | `me_sensor.applications.constrained`              |
| `app3_pareto.py`                      | NSGA-II Pareto front        | `me_sensor.applications.pareto_nsga2`             |
| `rebuild_all.py`                      | end-to-end pipeline         | all of the above as subprocesses                  |

The per-surrogate plot-orchestrators (`me_sensor.{admittance,signal,noise}.plot_all`)
have no file wrapper here on purpose -- run them via
`python -m me_sensor.<surrogate>.plot_all`. Each accepts the same
`--run-dir` / `--output-dir` / `--figures-dir` flags.

Each module can also be invoked directly as
`python -m me_sensor.<pkg>.<module>` -- `--help` prints the same help
text either way.

`rebuild_all.py` is the only non-trivial script: it drives the full
pipeline with `--only` and `--skip` flags, and dispatches each stage
as its own subprocess. The stages cover surrogate training (noise /
signal / admittance), per-surrogate analyze + plot bundles, the LOD
minimum optimisation, the five LOD measurement-vs-prediction stages
(consume `data/experimental/exp_data.mat`: voltage-error table,
all-bias table, per-bias single panels, all-operating-points analyzer,
and the test-predictions CSV analyzer), the four applications, and the
learning-curve study plus its analyzer plots. The learning-curve study
retrains each surrogate multiple times and dominates runtime; skip it
via `--skip learning_study learning_study_analyze` for a faster
end-to-end check.

Not included in the orchestrator: the raw-to-CSV noise preprocessing
pipeline (`me_sensor.noise.preprocess`). The training CSV it would
produce -- `data/fit_1overf_curves.csv` -- is already shipped with
the repository. Run preprocessing directly against
`data/experimental/exp_data.mat` if you want to regenerate that CSV.
