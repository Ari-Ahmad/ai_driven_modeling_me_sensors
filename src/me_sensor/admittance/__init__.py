"""me_sensor.admittance -- ``|Y|`` and ``phi`` surrogate (Section III.B).

Predicts admittance magnitude and phase from ``(u_ex, B0, f_ex)``.

Modules
-------
train                     Keras MLP training pipeline.
analyze                   Post-training metrics, parity tables, percentile selection.
learning_curve            Data-reduction study driver.
learning_curve_analyzer   Aggregates the raw learning-curve CSV into trend plots.
plot_parity               Predicted-vs-true scatter for ``|Y|`` and ``phi``.
plot_nrmse                Curve-level nRMSE distribution plots.
plot_examples             ``|Y|(f)`` and ``phi(f)`` overlays at selected operating points.
plot_loss_curve           Train+val loss curve (log y) from ``history.csv``.
plot_all                  Orchestrator: analyze + plot_parity + plot_nrmse + plot_examples + plot_loss_curve.
"""
