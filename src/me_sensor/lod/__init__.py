"""me_sensor.lod -- limit-of-detection estimator (Section II.C, Eq. 2; IV.E).

Computes ``LOD(f_ac) = NSD(f_ac) / (S_V(f_ac) * B_ac)`` with
``S_V = A_hat / B_hat_ac``, by composing the noise and signal surrogates
over a target ``(B0, u_ex)`` grid.

Modules
-------
estimator                       LOD primitives: grid evaluation, optimisation, regressor loaders.
plot                            CLI shell around ``estimator``: minimises LOD over (bias, voltage), writes JSON.
measurement                     Loader for the experimental LOD reference curves.
analyze_from_test_predictions   LOD from each surrogate's test-set predictions.
analyze_all_operating_points    LOD on the full measurement grid instead of held-out test rows.
plot_vs_uex_all_bias            LOD vs u_ex, one curve per bias field; measurement + ANN overlay.
plot_vs_uex_single_bias         Same comparison at a single fixed bias.
plot_vs_voltage_error           Measurement-only LOD-vs-u_ex with Taylor-propagated uncertainty.
"""
