"""me_sensor.studies -- cross-surrogate study drivers (Section IV.D).

Per-surrogate learning curves and analyzers live in their respective
sub-packages; this package hosts the two top-level orchestrators that
span all three surrogates.

Modules
-------
learning_curve   Dispatcher that runs the three per-surrogate ``learning_curve`` drivers as subprocesses.
analyze_all      Post-run orchestrator over the three per-surrogate ``learning_curve_analyzer`` modules.
"""
