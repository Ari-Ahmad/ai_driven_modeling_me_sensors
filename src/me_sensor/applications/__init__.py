"""me_sensor.applications -- three optimisation scenarios (Section V).

All three modules operate on the noise + signal surrogates via the
``me_sensor.lod.estimator`` facade.

Modules
-------
global_opt      Application I: unconstrained global LOD minimisation (DE + L-BFGS-B).
constrained    Application II: LOD minimisation under a u_ex window and an LOD ceiling.
pareto_nsga2   Application III: multi-objective LOD-vs-signal Pareto front (NSGA-II via pymoo).
"""
