"""I/O helper functions used across training and analysis pipelines.

The second half of this module implements the unified-vocabulary
loaders: every CSV under ``data/`` keeps the column names from the
measurement exports, and translation to the unified column vocabulary
(``u_ex_V``, ``B0_mT``, ``f_Hz``, ``|Y|_uS``, ``phi_deg``, ``A_V``,
``NSD_V_per_sqrtHz``) happens **only** inside these loaders.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from me_sensor.common.paths import repo_root


def safe_save_csv(df: pd.DataFrame, out_path: Path) -> Path:
    """Save a DataFrame to CSV; fall back to a timestamped sibling on PermissionError.

    The fallback path matters when the target file is open in spreadsheet
    software while a long pipeline is running.
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(out_path, index=False)
        return out_path
    except PermissionError:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        fallback = out_path.with_name(f"{out_path.stem}_{ts}{out_path.suffix}")
        df.to_csv(fallback, index=False)
        return fallback


_DEFAULT_ADMITTANCE_CSV = "data/admittance_curves.csv"
_DEFAULT_SIGNAL_CSV = "data/signal_training_data.csv"
_DEFAULT_FIT_1OVERF_CSV = "data/fit_1overf_curves.csv"


def load_admittance_curves(path: str | Path | None = None) -> pd.DataFrame:
    """Load ``data/admittance_curves.csv`` in the unified vocabulary.

    Source columns (measurement export):
        ``Biasfeld_mT, u_ex_V, Frequenz_Hz, Ymeas, Phase_rad, BendingMode``

    Returned columns:
        ``B0_mT, u_ex_V, f_Hz, |Y|_uS, phi_deg``

    ``Ymeas`` carries admittance magnitude in Siemens; it is multiplied by
    1e6 to produce ``|Y|_uS``. ``Phase_rad`` is mis-named in the source --
    the values are already in degrees -- so it is renamed to ``phi_deg``
    without unit conversion. The constant ``BendingMode`` column is
    dropped after validating that it equals 2 everywhere.
    """
    csv_path = _resolve(path, _DEFAULT_ADMITTANCE_CSV)
    df = pd.read_csv(csv_path)

    _validate_bending_mode(df, csv_path)
    df = df.drop(columns=["BendingMode"])

    df = df.rename(
        columns={
            "Biasfeld_mT": "B0_mT",
            "Frequenz_Hz": "f_Hz",
            "Phase_rad": "phi_deg",
        },
    )
    df["|Y|_uS"] = df["Ymeas"] * 1.0e6
    df = df.drop(columns=["Ymeas"])

    return df[["B0_mT", "u_ex_V", "f_Hz", "|Y|_uS", "phi_deg"]]


def load_signal_training_data(path: str | Path | None = None) -> pd.DataFrame:
    """Load ``data/signal_training_data.csv`` in the unified vocabulary.

    Source columns (measurement export):
        ``Biasfield_mT, Voltage_V, Signal_V``

    Returned columns:
        ``B0_mT, u_ex_V, A_V``
    """
    csv_path = _resolve(path, _DEFAULT_SIGNAL_CSV)
    df = pd.read_csv(csv_path)

    df = df.rename(
        columns={
            "Biasfield_mT": "B0_mT",
            "Voltage_V": "u_ex_V",
            "Signal_V": "A_V",
        },
    )
    return df[["B0_mT", "u_ex_V", "A_V"]]


def load_fit_1overf_curves(path: str | Path | None = None) -> pd.DataFrame:
    """Load ``data/fit_1overf_curves.csv`` in the unified vocabulary.

    The file uses ``;`` as the delimiter. Source columns:
        ``variant, voltage_idx, voltage_v, freq_hz, n_repeats,
        chosen_model, mean_data_v_per_sqrt_hz, std_data_v_per_sqrt_hz,
        fit_selected_v_per_sqrt_hz, residual_log10``

    Returned columns:
        ``variant, voltage_idx, u_ex_V, f_Hz, n_repeats, chosen_model,
        NSD_V_per_sqrtHz, NSD_std_V_per_sqrtHz, NSD_fit_V_per_sqrtHz,
        residual_log10``

    The ``B0_mT`` axis is encoded in the ``variant`` column (e.g.
    ``exp_data_0075`` for 0.075 mT). Callers that need a numeric bias
    should parse it from ``variant`` rather than relying on this loader
    to fabricate one.
    """
    csv_path = _resolve(path, _DEFAULT_FIT_1OVERF_CSV)
    df = pd.read_csv(csv_path, delimiter=";")

    df = df.rename(
        columns={
            "voltage_v": "u_ex_V",
            "freq_hz": "f_Hz",
            "mean_data_v_per_sqrt_hz": "NSD_V_per_sqrtHz",
            "std_data_v_per_sqrt_hz": "NSD_std_V_per_sqrtHz",
            "fit_selected_v_per_sqrt_hz": "NSD_fit_V_per_sqrtHz",
        },
    )
    return df[
        [
            "variant",
            "voltage_idx",
            "u_ex_V",
            "f_Hz",
            "n_repeats",
            "chosen_model",
            "NSD_V_per_sqrtHz",
            "NSD_std_V_per_sqrtHz",
            "NSD_fit_V_per_sqrtHz",
            "residual_log10",
        ]
    ]


def _resolve(path: str | Path | None, default_rel: str) -> Path:
    if path is None:
        return repo_root() / default_rel
    p = Path(path)
    return p if p.is_absolute() else (repo_root() / p)


def _validate_bending_mode(df: pd.DataFrame, csv_path: Path) -> None:
    if "BendingMode" not in df.columns:
        raise ValueError(
            f"{csv_path}: expected a 'BendingMode' column; got {list(df.columns)}",
        )
    unique = df["BendingMode"].unique()
    if list(unique) != [2]:
        raise ValueError(
            f"{csv_path}: BendingMode must be 2 everywhere; got unique values {unique!r}",
        )
