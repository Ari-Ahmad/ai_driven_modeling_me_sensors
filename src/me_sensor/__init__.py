"""me_sensor -- reference code for "AI-Driven Modeling of Modulated
Magnetoelectric Magnetic Field Sensors".

Sub-packages
------------
common         Shared utilities (metrics, I/O, seeding, plotting, configs).
admittance     Admittance magnitude ``|Y|`` and phase ``phi`` surrogate.
signal         Demodulated signal amplitude ``A_hat`` surrogate.
noise          Noise spectral density surrogate (preprocessing + 1/f fit + MLP).
lod            Limit-of-detection estimator and plotting helpers.
applications   Three optimisation scenarios: global, constrained, Pareto.
studies        Cross-surrogate data-reduction learning-curve study.
"""

from importlib.metadata import PackageNotFoundError, version

__all__ = [
    "common",
    "admittance",
    "signal",
    "noise",
    "lod",
    "applications",
    "studies",
]

try:
    __version__ = version("me-sensor-ai-surrogates")
except PackageNotFoundError:
    __version__ = "0.0.0+unknown"
