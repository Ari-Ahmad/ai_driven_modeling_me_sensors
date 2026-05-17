"""me_sensor.common -- cross-cutting utilities shared by every sub-package.

Modules
-------
io                        CSV save/list helpers + unified-vocabulary loaders.
metrics                   nRMSE, MAE, MSE, RMSE, R^2.
paths                     Repo-root resolution, directory creation.
plotting                  Illustrator-friendly matplotlib style + PNG/SVG/PDF saver.
mat_io                    Thin ``scipy.io.loadmat`` wrapper.
config                    YAML config loader + ``--override`` merger (``resolve``).
parsing                   CLI string parsers (``parse_csv_list``, ``parse_int_list``, ...).
repro                     Deterministic seeding + reproducibility-bundle writer.
run_io                    Timestamped run-directory creation + JSON writer.
learning_curve_analysis   Helpers shared by the per-surrogate learning-curve analyzers.
"""
