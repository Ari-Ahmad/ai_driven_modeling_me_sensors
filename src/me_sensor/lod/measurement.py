"""Shared measurement-side helpers for LOD analyses that consume
``data/experimental/exp_data.mat``.

The raw MAT archive stores per-variant structs with 3-D ``Signal`` /
``Noise`` arrays indexed by (frequency, voltage, repeat) plus their
matching frequency axes, the per-voltage ``LOD_5Hz`` repeats, and the
pre-aggregated ``meanLOD_5Hz`` / ``LOD_Error`` tables.

The helpers here centralise the three recurring operations that the
LOD-vs-measurement plots and analyses need:

- :func:`parse_bias_from_variant` -- decode the static-bias value from
  the variant key (e.g. ``exp_data_0075`` -> ``0.075 mT``).
- :func:`extract_signal_noise_repeat_stats` -- reduce the 3-D signal /
  noise spectra to per-voltage (mean, std, covariance) at a target
  frequency.
- :func:`sigma_lod_taylor` -- Taylor-propagate the Signal/NSD
  uncertainty, *including* the Signal-NSD covariance term, to the LOD
  uncertainty σ.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from me_sensor.common.mat_io import load_mat_dict


def default_mat_file() -> Path:
    return Path("data/experimental/exp_data.mat")


def load_exp_data(mat_file: Path) -> dict:
    """Load ``exp_data.mat`` and return the top-level ``exp_data`` dict."""
    data = load_mat_dict(Path(mat_file))
    exp_data = data.get("exp_data")
    if not isinstance(exp_data, dict):
        raise ValueError(f"MAT file does not contain dict-like key 'exp_data': {mat_file}")
    return exp_data


def parse_bias_from_variant(variant: str) -> float:
    """Decode ``exp_data_<digits>`` to bias in mT.

    ``exp_data_0075`` -> ``0.075``, ``exp_data_01`` -> ``0.1``,
    ``exp_data_015`` -> ``0.15``. The denominator is ``10**(len-1)`` so
    the first digit becomes the leading mT value and the remaining
    digits are the fractional part.
    """
    tail = str(variant).split("_")[-1].strip()
    if not tail.isdigit():
        raise ValueError(f"Cannot parse bias from variant '{variant}'.")
    iv = int(tail)
    denom = 10 ** max(1, len(tail) - 1)
    return float(iv) / float(denom)


def extract_measured_lod(exp_obj: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(voltage_V, lod_mean_T_per_sqrtHz)`` for one variant.

    Prefers the pre-aggregated ``meanLOD_5Hz`` field; falls back to
    the mean across repeat axis of ``LOD_5Hz``.
    """
    voltage = np.ravel(np.asarray(exp_obj["Voltage"], dtype=float))
    if "meanLOD_5Hz" in exp_obj:
        lod_mean_t = np.ravel(np.asarray(exp_obj["meanLOD_5Hz"], dtype=float))
    else:
        lod = np.atleast_2d(np.asarray(exp_obj["LOD_5Hz"], dtype=float))
        lod_mean_t = np.mean(lod, axis=1)
    return voltage, lod_mean_t


def extract_signal_noise_repeat_stats(
    exp_obj: dict,
    freq_hz: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per-voltage repeat statistics of Signal and NSD at ``freq_hz``.

    For each voltage index, pick the frequency bin closest to
    ``freq_hz`` (Signal and NSD have independent frequency axes per
    repeat) and accumulate the value across repeats.

    Returns ``(sig_mean, sig_std, noi_mean, noi_std, cov_sn)`` with
    shape ``(n_voltage,)`` each.
    """
    signal = np.asarray(exp_obj["Signal"], dtype=float)
    signal_f = np.asarray(exp_obj["Signal_f"], dtype=float)
    noise = np.asarray(exp_obj["Noise"], dtype=float)
    noise_f = np.asarray(exp_obj["Noise_f"], dtype=float)

    if signal.ndim != 3 or signal_f.ndim != 3 or noise.ndim != 3 or noise_f.ndim != 3:
        raise ValueError(
            "Signal / Signal_f / Noise / Noise_f must be 3-D arrays (freq, voltage, repeat)."
        )

    n_voltage = signal.shape[1]
    sig_mean = np.zeros(n_voltage, dtype=float)
    sig_std = np.zeros(n_voltage, dtype=float)
    noi_mean = np.zeros(n_voltage, dtype=float)
    noi_std = np.zeros(n_voltage, dtype=float)
    cov_sn = np.zeros(n_voltage, dtype=float)

    for vidx in range(n_voltage):
        sig_vals: list[float] = []
        noi_vals: list[float] = []

        for rid in range(signal.shape[2]):
            fvec = signal_f[:, vidx, rid]
            i = int(np.argmin(np.abs(fvec - float(freq_hz))))
            sig_vals.append(float(signal[i, vidx, rid]))
        for rid in range(noise.shape[2]):
            fvec = noise_f[:, vidx, rid]
            i = int(np.argmin(np.abs(fvec - float(freq_hz))))
            noi_vals.append(float(noise[i, vidx, rid]))

        s = np.asarray(sig_vals, dtype=float)
        n = np.asarray(noi_vals, dtype=float)
        sig_mean[vidx] = float(np.mean(s))
        sig_std[vidx] = float(np.std(s, ddof=0))
        noi_mean[vidx] = float(np.mean(n))
        noi_std[vidx] = float(np.std(n, ddof=0))

        n_common = int(min(len(s), len(n)))
        if n_common >= 2:
            cov_sn[vidx] = float(np.cov(s[:n_common], n[:n_common], ddof=0)[0, 1])
        else:
            cov_sn[vidx] = 0.0

    return sig_mean, sig_std, noi_mean, noi_std, cov_sn


def sigma_lod_taylor(
    sig_mean: np.ndarray,
    sig_std: np.ndarray,
    noi_mean: np.ndarray,
    noi_std: np.ndarray,
    cov_sn: np.ndarray,
    b_ac_t: float,
) -> np.ndarray:
    """Taylor-propagate Signal/NSD uncertainty to LOD uncertainty.

    LOD = NSD · B_ac / |A|, so the variance with covariance reads

        var(LOD) = (B_ac/A)^2 · var(NSD)
                 + (NSD · B_ac / A^2)^2 · var(A)
                 − 2 · (B_ac/A) · (NSD · B_ac / A^2) · cov(A, NSD)

    The sign of the mixed term is written as ``+ 2·dN·dA·cov`` below
    because ``d_l_d_a = −NSD·B_ac / A^2`` already carries the minus.
    """
    eps = 1e-15
    a_abs = np.abs(np.asarray(sig_mean, dtype=float))
    valid = a_abs > eps
    a_mu = np.where(valid, a_abs, 1.0)
    d_l_d_n = b_ac_t / a_mu
    d_l_d_a = -(noi_mean * b_ac_t) / (a_mu * a_mu)
    var_l = (
        (d_l_d_n**2) * (noi_std**2) + (d_l_d_a**2) * (sig_std**2) + 2.0 * d_l_d_n * d_l_d_a * cov_sn
    )
    return np.where(valid, np.sqrt(np.maximum(var_l, 0.0)), np.nan)


def sigma_lod_taylor_scalar(
    signal_vals: np.ndarray,
    noise_vals: np.ndarray,
    b_ac_t: float,
) -> tuple[float, float]:
    """Scalar flavour of :func:`sigma_lod_taylor` for a single voltage.

    Returns ``(sigma_lod_T_per_sqrtHz, cov_signal_nsd)``. Used by
    ``plot_vs_voltage_error`` where repeats are iterated voltage by
    voltage.
    """
    eps = 1e-15
    n = int(min(len(signal_vals), len(noise_vals)))
    if n <= 0:
        return float("nan"), float("nan")

    a = np.asarray(signal_vals[:n], dtype=float)
    nsd = np.asarray(noise_vals[:n], dtype=float)

    mu_a = float(np.mean(a))
    mu_n = float(np.mean(nsd))
    var_a = float(np.var(a, ddof=0))
    var_n = float(np.var(nsd, ddof=0))
    cov_an = float(np.cov(a, nsd, ddof=0)[0, 1]) if n >= 2 else 0.0

    if abs(mu_a) <= eps:
        return float("nan"), cov_an

    d_l_d_n = b_ac_t / abs(mu_a)
    d_l_d_a = -(mu_n * b_ac_t) / (mu_a * mu_a)

    var_l = (d_l_d_n**2) * var_n + (d_l_d_a**2) * var_a + 2.0 * d_l_d_n * d_l_d_a * cov_an
    sigma_l = float(np.sqrt(max(var_l, 0.0)))
    return sigma_l, cov_an
