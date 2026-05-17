"""me_sensor.signal -- demodulated signal amplitude surrogate (Section III.B).

Predicts ``A_hat`` at the test-field frequency (``f_ac = 5 Hz``) from
``(u_ex, B0)``. Falls back to ``sklearn`` MLP if TensorFlow is unavailable.

Modules
-------
train                     Keras MLP with Huber loss and per-voltage sample weighting.
analyze                   Huber-delta sweep, per-voltage nRMSE, relative-error tables.
learning_curve            Data-reduction study driver (10 repeats per fraction).
learning_curve_analyzer   Aggregates the learning-curve CSV into trend plots.
plot_parity               Predicted-vs-true scatter for ``A_V``.
plot_contour              ``A_V(B0, u_ex)`` contour map.
plot_heatmap              Heatmap of absolute / relative errors.
plot_sorted_error         Rank-sorted relative-error curve.
plot_examples             ``A_V(B0)`` overlays at fixed ``u_ex``.
plot_loss_curve           Train+val loss curve (log y) from ``history.csv``.
plot_all                  Orchestrator: runs analyze + all standalone plotters.
"""
