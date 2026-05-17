# data/

Training and analysis tables consumed by the surrogate models. Files
are LF-normalised per `.gitattributes`.

## Contents

| File                          | Size    | Rows     | Consumed by                         |
|-------------------------------|---------|---------:|-------------------------------------|
| `admittance_curves.csv`       | 7.9 MB  | 198 495  | admittance surrogate |
| `fit_1overf_curves.csv`       | 2.2 MB  |  18 375  | NSD surrogate        |
| `signal_training_data.csv`    | 4.0 KB  |      75  | signal surrogate     |
| `experimental/exp_data.mat`   | 4.2 MB  | --        | LOD measurement-vs-prediction analyses and noise preprocessing |

Row counts exclude the header line. A fourth product,
`noise_spectra_cleaned.csv`, is **generated on demand** by the noise
preprocessing pipeline and is not tracked here.

`experimental/exp_data.mat` is the raw measurement archive: per-variant
structs with the measured Signal and NSD spectra (3-D arrays indexed
by frequency, voltage, and repeat), their frequency axes, and the
derived `meanLOD_5Hz` / `LOD_Error` tables. It feeds both the noise
preprocessing pipeline and the measurement-vs-prediction LOD analyses
in `me_sensor.lod` that require per-operating-point repeat statistics
(used to propagate the measurement uncertainty σ via a Taylor
expansion with the Signal/NSD covariance term).

## Integrity (SHA-256, LF-normalised form)

```
02a1704c1150560f99c19dcfbb8df5239476c2cbaca843c3ed7cd94b24c84b7e  admittance_curves.csv
26c4b1b56798d0afd75baaf44801129badb11f5e34f0cecff1ce13e8c12c92ce  fit_1overf_curves.csv
fd8d440bb7c988b69ffc661c67976dbbff0158bf1f02f9f0bbc7d204f478b934  signal_training_data.csv
f9938ea0b4ad4df05fd0a01627cba177a72abeca83a6bc096cc89bffbfb970dd  experimental/exp_data.mat
```

Verify locally with `sha256sum data/*.csv data/experimental/*.mat`.
Any change to these files should be accompanied by a commit that
updates the hashes in this README.

## Schema per file

### `admittance_curves.csv`  (delimiter: `,`)

| Column        | Type  | Unit   | Paper symbol        | Notes                                           |
|---------------|-------|--------|---------------------|-------------------------------------------------|
| `Biasfeld_mT` | float | mT     | B₀                  | Static magnetic bias flux density (9 levels).   |
| `u_ex_V`      | float | V      | u<sub>ex</sub>      | Excitation voltage amplitude (up to 55 levels). |
| `Frequenz_Hz` | float | Hz     | f                   | Frequency axis; 401 points per operating point. |
| `Ymeas`       | float | S      | \|Y\|               | Admittance magnitude **in Siemens** -- loaders multiply by 1 × 10⁶ to match the paper's µS convention. |
| `Phase_rad`   | float | deg    | φ                   | **Column name is misleading**: values are in degrees, not radians (range ≈ 81°..93° near resonance). Loaders rename to `phi_deg` without unit conversion. |
| `BendingMode` | int   | --      | --                   | Constant `2` (second bending mode); dropped by loaders. |

Grid: 495 unique (bias, u<sub>ex</sub>) operating points × 401 frequency
points per operating point. Across all operating points, 703 distinct
frequency values appear (not every operating point uses the same grid).

### `fit_1overf_curves.csv`  (delimiter: `;`)

| Column                        | Type  | Unit       | Notes                                               |
|-------------------------------|-------|------------|-----------------------------------------------------|
| `variant`                     | str   | --          | Source-measurement identifier (e.g. `exp_data_0075`). |
| `voltage_idx`                 | int   | --          | Ordinal index of the excitation voltage.            |
| `voltage_v`                   | float | V          | Excitation voltage amplitude.                       |
| `freq_hz`                     | float | Hz         | Frequency axis; 1.2 Hz .. 50 Hz.                    |
| `n_repeats`                   | int   | --          | Number of measurement repeats folded into this row. |
| `chosen_model`                | str   | --          | One of `one_over_f`, `one_over_f_plus_c`, `one_over_f_shifted_plus_c`. |
| `mean_data_v_per_sqrt_hz`     | float | V/√Hz      | Mean measured NSD across repeats.                   |
| `std_data_v_per_sqrt_hz`      | float | V/√Hz      | Standard deviation across repeats.                  |
| `fit_selected_v_per_sqrt_hz`  | float | V/√Hz      | NSD from the selected fit model evaluated at `freq_hz`. |
| `residual_log10`              | float | log₁₀(V/√Hz) | log-residual between data and fit.                |

Grid: 5 bias levels × 15 excitation voltages × ~245 frequency points per
curve, totalling 18 375 rows.

### `signal_training_data.csv`  (delimiter: `,`)

| Column         | Type  | Unit | Paper symbol        | Notes                                  |
|----------------|-------|------|---------------------|----------------------------------------|
| `Biasfield_mT` | float | mT   | B₀                  | Static magnetic bias (5 levels: 0.075, 0.1, 0.125, 0.15, 0.175). |
| `Voltage_V`    | float | V    | u<sub>ex</sub>      | Excitation voltage amplitude (15 levels: 0.005 .. 0.2). |
| `Signal_V`     | float | V    | Â                   | Demodulated signal amplitude (range ≈ 1.4 × 10⁻⁵ .. 2.5 × 10⁻³). |

Grid: 5 bias × 15 voltage = 75 operating points.

## Unified column vocabulary

The repository uses a unified column vocabulary across loaders. CSV
files preserve the column names of the original measurement files;
translation happens inside `src/me_sensor/common/io.py` during loading.

| Loader column        | Unit       | Source columns this maps from                       |
|----------------------|------------|-----------------------------------------------------|
| `u_ex_V`             | V          | `u_ex_V`, `Voltage_V`, `voltage_v`                  |
| `B0_mT`              | mT         | `Biasfeld_mT`, `Biasfield_mT`                       |
| `f_Hz`               | Hz         | `Frequenz_Hz`, `freq_hz`                            |
| `\|Y\|_uS`           | µS         | `Ymeas` (after × 1 × 10⁶ scaling from S to µS)      |
| `phi_deg`            | deg        | `Phase_rad` (no unit conversion -- already degrees)  |
| `A_V`                | V          | `Signal_V`                                          |
| `NSD_V_per_sqrtHz`   | V/√Hz      | `mean_data_v_per_sqrt_hz`, `fit_selected_v_per_sqrt_hz` |

## Provenance

All tables in this directory are derived from measurements on a
ΔE-effect magnetoelectric sensor operated in the second bending mode.
Acquisition setup, measurement sequence, and preprocessing chain are
described in Section II.A and III.A of the paper.
