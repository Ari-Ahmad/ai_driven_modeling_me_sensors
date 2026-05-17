"""me_sensor.noise -- noise spectral density surrogate (Section III.A).

PyTorch MLP mapping ``(u_ex, B0, f)`` to a fitted NSD value, on top of a
four-stage raw-spectrum cleaning pipeline plus a 1/f fit.

Modules
-------
preprocess                    Top-level orchestrator over the four cleaning stages + the 1/f fit.
preprocess_export             Stage 01: MAT archive -> long-form CSV.
preprocess_carrier_peak       Stage 02: removes the 500 Hz lock-in carrier spike.
preprocess_systematic_peak    Stage 03: removes recurring line harmonics / fixed resonances.
preprocess_multiline_artifacts  Stage 04: removes per-spectrum artefacts with a baseline estimator.
fit_1overf                    1/f fit with automatic model selection.
model                         PyTorch MLP architecture used by ``train``.
dataset                       Dataset dataclass + CSV loader.
splitting                     Train/val/test splitters with forced-test-row mask.
train                         Training driver with deterministic seeding and reproducibility bundle.
learning_curve                Data-reduction study driver.
learning_curve_analyzer       Aggregates the raw learning-curve CSV into trend plots.
plot_common                   Shared loaders and aggregators used by every plot module.
plot_parity                   Predicted-vs-true scatter for a chosen split.
plot_contour                  ``NSD(B0, u_ex)`` contour at a chosen frequency.
plot_examples                 Example-curve overlays at selected nRMSE percentiles.
plot_heatmap                  nRMSE heatmap over the (B0, u_ex) grid.
plot_nrmse                    Rank-sorted nRMSE curve with percentile bands.
plot_worst_curves             Grid of the N worst-nRMSE curves.
plot_loss_curve               Train+val loss curve (log y) from ``training_history.csv``.
plot_all                      Orchestrator: parity, nRMSE, heatmap, examples, contour, worst_curves, loss_curve.
"""
