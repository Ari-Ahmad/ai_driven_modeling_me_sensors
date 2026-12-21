"""LOD computation primitives: regressors, grid evaluation, optimisation.

The paper defines the limit of detection at a test-signal frequency
``f_ac`` as

    LOD(f_ac) = NSD(f_ac) / (S_V(f_ac) * B_ac)

with voltage sensitivity ``S_V = A_hat / B_hat_ac`` (Section II.C, Eq. 2).
The numbers come from composing the noise and signal surrogates over a
target ``(B0, u_ex)`` grid.

This module is the home for everything LOD-related except the CLI driver
(``me_sensor.lod.plot``) and the figure-producing scripts
(``me_sensor.lod.plot_vs_*``).
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import joblib
import numpy as np
import torch
from scipy import optimize
from torch import nn

DEFAULT_OLD_SIGNAL_MODEL_NAME = "mlp_signal_model.keras"
DEFAULT_OLD_SIGNAL_SCALER_X = "scaler_X.pkl"
DEFAULT_OLD_SIGNAL_SCALER_Y = "scaler_y.pkl"


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: Sequence[int]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = int(in_dim)
        for h in hidden:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.ReLU())
            prev = int(h)
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


@dataclass
class TorchRegressor:
    """PyTorch-backed :class:`RegressorLike` for the noise surrogate.

    The trained checkpoint stores the feature column order, the per-feature
    mean/std used for normalisation, and the per-target mean/std applied
    to the raw network output. ``log_target=True`` indicates that the
    network was trained on ``log10(target)``, in which case the predict
    pipeline raises the unnormalised output back to a linear value.
    """

    model: nn.Module
    feature_columns: list[str]
    x_mean: np.ndarray
    x_std: np.ndarray
    y_mean: float
    y_std: float
    log_target: bool
    device: torch.device

    def _feature_values(
        self,
        feature: str,
        bias_mT: np.ndarray,
        voltage_V: np.ndarray,
        freq_hz: np.ndarray | None,
    ) -> np.ndarray:
        f = feature.strip().lower()
        if f in {"bias_field_mt", "biasfield_mt", "bias_m_t", "bias_mt", "bias"}:
            return bias_mT
        if f in {"voltage_v", "volt_v", "voltage", "volt"}:
            return voltage_V
        if f in {"freq_hz", "frequency_hz", "frequency", "freq"}:
            if freq_hz is None:
                raise ValueError(
                    f"Feature '{feature}' requires frequency input, but freq_hz was not provided."
                )
            return freq_hz
        raise ValueError(
            f"Unsupported feature column '{feature}'. "
            "Expected bias/voltage/(optional)frequency feature names."
        )

    def predict(
        self,
        *,
        bias_mT: np.ndarray,
        voltage_V: np.ndarray,
        freq_hz: np.ndarray | None = None,
        batch_size: int = 4096,
    ) -> np.ndarray:
        if freq_hz is None:
            b, v = np.broadcast_arrays(
                np.asarray(bias_mT, dtype=float), np.asarray(voltage_V, dtype=float)
            )
            f = None
        else:
            b, v, f = np.broadcast_arrays(
                np.asarray(bias_mT, dtype=float),
                np.asarray(voltage_V, dtype=float),
                np.asarray(freq_hz, dtype=float),
            )

        shape = b.shape
        cols: list[np.ndarray] = []
        for name in self.feature_columns:
            cols.append(self._feature_values(name, b, v, f).ravel())
        x = np.stack(cols, axis=1).astype(np.float32)

        x_norm = (x - self.x_mean.astype(np.float32)) / self.x_std.astype(np.float32)
        x_tensor = torch.from_numpy(x_norm).to(self.device)
        preds: list[np.ndarray] = []
        self.model.eval()
        with torch.no_grad():
            n = x_tensor.shape[0]
            for i in range(0, n, int(batch_size)):
                yb = self.model(x_tensor[i : i + int(batch_size)]).detach().cpu().numpy()
                preds.append(yb.astype(np.float64))
        y_norm_pred = np.concatenate(preds, axis=0)
        y_pred = y_norm_pred * float(self.y_std) + float(self.y_mean)
        if bool(self.log_target):
            y_pred = np.power(10.0, y_pred)
        return y_pred.reshape(shape)


class RegressorLike(Protocol):
    """Common predict-API for the noise and signal surrogates.

    Both the PyTorch noise regressor and the Keras signal regressor are
    wrapped behind this Protocol so the LOD numerics never see either
    framework. Inputs are always passed as keyword arguments and may be
    arbitrary broadcast-compatible NumPy arrays; the result has the
    common broadcast shape. The signal model ignores ``freq_hz`` while
    the noise model requires it.
    """

    def predict(
        self,
        *,
        bias_mT: np.ndarray,
        voltage_V: np.ndarray,
        freq_hz: np.ndarray | None = None,
        batch_size: int = 4096,
    ) -> np.ndarray: ...


@dataclass
class KerasSignalRegressor:
    """Keras-backed :class:`RegressorLike` for the AI-2026 signal model.

    Wraps the legacy 2-input (bias, voltage) Keras model together with
    its sklearn ``StandardScaler`` pair, so that the LOD numerics see
    the same keyword API as the PyTorch noise regressor.
    """

    model: object
    scaler_x: object
    scaler_y: object

    def predict(
        self,
        *,
        bias_mT: np.ndarray,
        voltage_V: np.ndarray,
        freq_hz: np.ndarray | None = None,
        batch_size: int = 4096,
    ) -> np.ndarray:
        del freq_hz  # signal model uses only (bias, voltage)
        b, v = np.broadcast_arrays(
            np.asarray(bias_mT, dtype=float), np.asarray(voltage_V, dtype=float)
        )
        shape = b.shape
        x = np.column_stack([b.ravel(), v.ravel()]).astype(np.float32)
        x_scaled = self.scaler_x.transform(x)
        y_scaled = self.model.predict(x_scaled, batch_size=int(batch_size), verbose=0)
        y = self.scaler_y.inverse_transform(y_scaled)
        return np.asarray(y, dtype=float).reshape(shape)


def _default_noise_ckpt() -> Path:
    """Newest ``mlp_model.pt`` under ``outputs/noise/``, or a placeholder
    path if nothing has been trained yet (so ``--help`` still renders on
    a fresh clone).
    """
    root = Path("outputs/noise")
    if root.exists():
        cands = sorted(root.rglob("mlp_model.pt"), key=lambda p: p.stat().st_mtime)
        if cands:
            return cands[-1]
    return root / "checkpoints" / "<train-first>" / "mlp_model.pt"


def _default_old_signal_runs_root() -> Path:
    return Path("outputs/signal")


def _default_out_dir() -> Path:
    return Path("outputs/lod")


def choose_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device=cuda requested but CUDA is not available.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _transform_bias(bias: np.ndarray, mode: str) -> np.ndarray:
    b = np.asarray(bias, dtype=float)
    if mode == "as_is":
        return b
    if mode == "abs":
        return np.abs(b)
    if mode == "neg_abs":
        return -np.abs(b)
    raise ValueError(f"Unsupported bias mode: {mode}")


def load_regressor(checkpoint_path: Path, device: torch.device) -> TorchRegressor:
    cp = Path(checkpoint_path).resolve()
    if not cp.exists():
        raise FileNotFoundError(f"Checkpoint not found: {cp}")

    state = torch.load(cp, map_location="cpu")
    if not isinstance(state, dict) or "state_dict" not in state:
        raise ValueError(f"Unsupported checkpoint format at: {cp}")

    feature_columns = list(state.get("feature_columns", []))
    if not feature_columns:
        raise ValueError(f"Checkpoint {cp} missing non-empty 'feature_columns'.")
    hidden_layers = list(state.get("hidden_layers", []))
    if not hidden_layers:
        raise ValueError(f"Checkpoint {cp} missing non-empty 'hidden_layers'.")

    x_mean = np.asarray(state.get("x_mean", []), dtype=float)
    x_std = np.asarray(state.get("x_std", []), dtype=float)
    if x_mean.size != len(feature_columns) or x_std.size != len(feature_columns):
        raise ValueError(
            f"Checkpoint {cp} has inconsistent scaler sizes: "
            f"x_mean={x_mean.size}, x_std={x_std.size}, features={len(feature_columns)}"
        )
    x_std = np.where(np.abs(x_std) < 1e-12, 1.0, x_std)

    model = MLP(in_dim=len(feature_columns), hidden=hidden_layers)
    model.load_state_dict(state["state_dict"])
    model.to(device)
    model.eval()

    return TorchRegressor(
        model=model,
        feature_columns=feature_columns,
        x_mean=x_mean,
        x_std=x_std,
        y_mean=float(state.get("y_mean", 0.0)),
        y_std=float(state.get("y_std", 1.0)),
        log_target=bool(state.get("log_target", False)),
        device=device,
    )


def resolve_old_signal_single_run_dir(runs_root: Path, run_name: str | None) -> Path:
    root = Path(runs_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Signal runs root not found: {root}")

    if run_name:
        single = root / str(run_name)
        if single.exists():
            return single
        matches = [d for d in root.rglob(str(run_name)) if d.is_dir()]
        if not matches:
            raise FileNotFoundError(f"Signal run not found: {run_name} under {root}")
        matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return matches[0]

    candidates: list[Path] = []
    for model_path in root.rglob(DEFAULT_OLD_SIGNAL_MODEL_NAME):
        d = model_path.parent
        sx = d / DEFAULT_OLD_SIGNAL_SCALER_X
        sy = d / DEFAULT_OLD_SIGNAL_SCALER_Y
        if sx.exists() and sy.exists():
            candidates.append(d)

    if not candidates:
        raise FileNotFoundError(
            "No valid signal run found under "
            f"{root} with {DEFAULT_OLD_SIGNAL_MODEL_NAME}, "
            f"{DEFAULT_OLD_SIGNAL_SCALER_X}, {DEFAULT_OLD_SIGNAL_SCALER_Y}"
        )

    candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return candidates[0]


def load_old_signal_keras_regressor(
    runs_root: Path, run_name: str | None
) -> tuple[KerasSignalRegressor, dict]:
    single = resolve_old_signal_single_run_dir(runs_root=runs_root, run_name=run_name)
    model_path = single / DEFAULT_OLD_SIGNAL_MODEL_NAME
    scaler_x_path = single / DEFAULT_OLD_SIGNAL_SCALER_X
    scaler_y_path = single / DEFAULT_OLD_SIGNAL_SCALER_Y

    try:
        import tensorflow as tf
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(
            "TensorFlow is required to load the old AI-2026 signal Keras model. "
            "Install with: pip install tensorflow"
        ) from exc

    model = tf.keras.models.load_model(model_path, compile=False)
    scaler_x = joblib.load(scaler_x_path)
    scaler_y = joblib.load(scaler_y_path)

    reg = KerasSignalRegressor(model=model, scaler_x=scaler_x, scaler_y=scaler_y)
    info = {
        "source": "ai2026_keras_auto",
        "run_dir": str(single.resolve()),
        "single_run_dir": str(single.resolve()),
        "model_path": str(model_path.resolve()),
        "scaler_x_path": str(scaler_x_path.resolve()),
        "scaler_y_path": str(scaler_y_path.resolve()),
    }
    return reg, info


def lod_from_signal_noise(
    signal_v: np.ndarray, noise_v_per_sqrt_hz: np.ndarray, b_ac_t: float, eps: float
) -> np.ndarray:
    """Compose LOD = noise * B_ac / |signal|, in nT/sqrt(Hz).

    The factor ``1e9`` converts T -> nT. Points where ``|signal| < eps``
    become NaN rather than blowing up; the ``eps`` clip on the
    denominator only prevents the division itself from producing inf.
    """
    sig_abs = np.abs(np.asarray(signal_v, dtype=float))
    denom = np.maximum(sig_abs, float(eps))
    lod = (np.asarray(noise_v_per_sqrt_hz, dtype=float) * float(b_ac_t) / denom) * 1e9
    return np.where(sig_abs < float(eps), np.nan, lod)


def evaluate_lod_grid(
    noise_reg: RegressorLike,
    signal_reg: RegressorLike,
    b_range: tuple[float, float],
    v_range: tuple[float, float],
    grid_n_b: int,
    grid_n_v: int,
    f_noise_hz: float,
    b_ac_t: float,
    eps: float,
    batch_size: int,
    noise_bias_mode: str = "as_is",
    signal_bias_mode: str = "as_is",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate the LOD on a regular ``(B0, u_ex)`` grid.

    Builds a uniform ``grid_n_b * grid_n_v`` mesh, queries both
    surrogates at the noise-evaluation frequency ``f_noise_hz``, and
    composes the result via :func:`lod_from_signal_noise`. The two
    ``*_bias_mode`` flags let callers map the grid bias through ``abs``,
    ``-abs``, or pass it ``as_is`` -- separately per regressor, because
    the surrogates were trained on different bias sign conventions.
    Returns the ``(B, V, LOD)`` arrays, all with shape ``(grid_n_b,
    grid_n_v)``.
    """
    b_vals = np.linspace(float(b_range[0]), float(b_range[1]), int(grid_n_b))
    v_vals = np.linspace(float(v_range[0]), float(v_range[1]), int(grid_n_v))
    b_grid, v_grid = np.meshgrid(b_vals, v_vals, indexing="ij")

    b_sig = _transform_bias(b_grid, mode=str(signal_bias_mode))
    b_noi = _transform_bias(b_grid, mode=str(noise_bias_mode))

    sig = signal_reg.predict(
        bias_mT=b_sig,
        voltage_V=v_grid,
        freq_hz=None,
        batch_size=batch_size,
    )
    noi = noise_reg.predict(
        bias_mT=b_noi,
        voltage_V=v_grid,
        freq_hz=np.full_like(b_grid, float(f_noise_hz)),
        batch_size=batch_size,
    )
    lod = lod_from_signal_noise(sig, noi, b_ac_t=b_ac_t, eps=eps)
    return b_grid, v_grid, lod


def optimize_operating_point(
    noise_reg: RegressorLike,
    signal_reg: RegressorLike,
    args,
) -> dict:
    """Minimise LOD over ``(B0, u_ex)`` with Differential Evolution + L-BFGS-B.

    DE handles the global search inside the rectangular bounds drawn from
    ``args.bias_min/max`` and ``args.volt_min/max``; an L-BFGS-B polish
    refines the final point unless ``args.no_polish`` is set. Out-of-bounds
    proposals and failed surrogate calls return a sentinel of ``1e12`` so
    the optimiser stays inside the feasible box without the bounds being
    a hard constraint at the SciPy level. The cache deduplicates repeated
    queries at the same point (rounded to 6 decimals).

    Returns a JSON-friendly dict with the DE result, the polished result,
    the search bounds, and the bias-mode + checkpoint provenance used to
    build the regressors.
    """
    cache: dict[tuple[float, float], float] = {}
    bias_bounds = (float(args.bias_min), float(args.bias_max))
    volt_bounds = (float(args.volt_min), float(args.volt_max))

    def cache_key(b: float, v: float, ndigits: int = 6) -> tuple[float, float]:
        return (round(float(b), ndigits), round(float(v), ndigits))

    def objective(x: np.ndarray) -> float:
        b, v = float(x[0]), float(x[1])
        if not (bias_bounds[0] <= b <= bias_bounds[1] and volt_bounds[0] <= v <= volt_bounds[1]):
            return 1e12

        key = cache_key(b, v)
        if key in cache:
            return cache[key]

        try:
            b_sig = float(
                _transform_bias(np.array([key[0]], dtype=float), mode=str(args.signal_bias_mode))[0]
            )
            b_noi = float(
                _transform_bias(np.array([key[0]], dtype=float), mode=str(args.noise_bias_mode))[0]
            )
            s = float(
                signal_reg.predict(
                    bias_mT=np.array([b_sig], dtype=float),
                    voltage_V=np.array([key[1]], dtype=float),
                    freq_hz=None,
                    batch_size=max(1, int(args.batch_size)),
                )[0]
            )
            n = float(
                noise_reg.predict(
                    bias_mT=np.array([b_noi], dtype=float),
                    voltage_V=np.array([key[1]], dtype=float),
                    freq_hz=np.array([float(args.f_noise_hz)], dtype=float),
                    batch_size=max(1, int(args.batch_size)),
                )[0]
            )
            lod = lod_from_signal_noise(
                signal_v=np.array([s], dtype=float),
                noise_v_per_sqrt_hz=np.array([n], dtype=float),
                b_ac_t=float(args.b_ac_t),
                eps=float(args.eps),
            )[0]
            val = float(lod) if np.isfinite(lod) else 1e12
        except Exception:
            val = 1e12

        cache[key] = val
        return val

    bounds = [bias_bounds, volt_bounds]
    t0 = time.time()
    de_res = optimize.differential_evolution(
        objective,
        bounds=bounds,
        popsize=int(args.de_popsize),
        maxiter=int(args.de_maxiter),
        tol=1e-6,
        polish=False,
        seed=int(args.de_seed),
        updating="deferred",
    )
    de_elapsed_s = float(time.time() - t0)

    b_de, v_de = float(de_res.x[0]), float(de_res.x[1])
    lod_de = float(de_res.fun)

    if bool(args.no_polish):
        b_final, v_final, lod_final = b_de, v_de, lod_de
        polish_success = None
        polish_message = "disabled"
    else:
        polish = optimize.minimize(
            objective,
            x0=[b_de, v_de],
            bounds=bounds,
            method="L-BFGS-B",
        )
        b_final, v_final = float(polish.x[0]), float(polish.x[1])
        lod_final = float(polish.fun)
        polish_success = bool(polish.success)
        polish_message = str(polish.message)

    return {
        "b_opt_de_mT": b_de,
        "v_opt_de_V": v_de,
        "lod_opt_de_nT_per_sqrtHz": lod_de,
        "b_opt_final_mT": b_final,
        "v_opt_final_V": v_final,
        "lod_opt_final_nT_per_sqrtHz": lod_final,
        "f_noise_eval_hz": float(args.f_noise_hz),
        "b_ac_T": float(args.b_ac_t),
        "eps": float(args.eps),
        "bounds": {
            "bias_mT": [bias_bounds[0], bias_bounds[1]],
            "voltage_V": [volt_bounds[0], volt_bounds[1]],
        },
        "de": {
            "popsize": int(args.de_popsize),
            "maxiter": int(args.de_maxiter),
            "seed": int(args.de_seed),
            "elapsed_s": de_elapsed_s,
            "nit": int(getattr(de_res, "nit", -1)),
            "nfev": int(getattr(de_res, "nfev", -1)),
        },
        "polish": {
            "enabled": not bool(args.no_polish),
            "success": polish_success,
            "message": polish_message,
        },
        "noise_artifacts": {"checkpoint": str(Path(args.noise_ckpt).resolve())},
        "signal_artifacts": getattr(args, "_signal_artifacts", {}),
        "bias_modes": {
            "noise": str(args.noise_bias_mode),
            "signal": str(args.signal_bias_mode),
        },
    }


__all__ = [
    "DEFAULT_OLD_SIGNAL_MODEL_NAME",
    "DEFAULT_OLD_SIGNAL_SCALER_X",
    "DEFAULT_OLD_SIGNAL_SCALER_Y",
    "KerasSignalRegressor",
    "MLP",
    "RegressorLike",
    "TorchRegressor",
    "_default_noise_ckpt",
    "_default_old_signal_runs_root",
    "_default_out_dir",
    "_transform_bias",
    "choose_device",
    "evaluate_lod_grid",
    "load_old_signal_keras_regressor",
    "load_regressor",
    "lod_from_signal_noise",
    "optimize_operating_point",
    "resolve_old_signal_single_run_dir",
]
