"""
Unified cross-validated penalized GLM estimator.

Supports scalar-response losses including squared_error, logistic, poisson,
gamma, inverse_gaussian, negative_binomial, tweedie, quantile, and the
maintained robust-loss families, plus a separate survival-aware ``cox_ph``
path with its supported penalty types (l1, l2, elasticnet, scad, mcp).

Optimizations:
- Warm-start across alpha values (descending order)
- Batch eigendecomposition for squared_error + l2 (CPU/CuPy/Torch)
- Precomputed loss function and cached validation data per fold
- Minimal D2H transfers
"""

from __future__ import annotations

__all__ = ["PenalizedGLM_CV"]

import copy
import logging
import warnings

logger = logging.getLogger(__name__)
from typing import Optional, Union

import numpy as np

from statgpu._config import Device
from statgpu.backends import _to_numpy
from statgpu.backends._array_ops import (
    _copy_arr,
    _linalg_exception_is_rank_failure,
    _soft_threshold,
    _xp_zeros,
    _zeros,
)
from statgpu.backends._utils import _to_float_scalar
from statgpu.cross_validation._base import (
    CVEstimatorBase,
    _coerce_cv_indices,
    _cuda_backend_available,
    kfold_indices,
)
from statgpu.solvers._utils import _nesterov_momentum


# ---------------------------------------------------------------------------
# Numerical constants for GLM loss computation (shared across CV paths)
# ---------------------------------------------------------------------------

# Eta clipping bounds (prevents overflow in exp/link functions)
_ETA_CLIP_STANDARD = 30.0       # Poisson, Gamma, NB, InvGauss
_ETA_CLIP_TWEEDIE = 50.0        # Tweedie (wider range for mu^p stability)
_ETA_CLIP_LOGISTIC = 500.0      # Logistic (sigmoid saturates, safe range)

# Mu clipping bounds (prevents division by zero / log(0))
_MU_LO = 1e-10                  # Standard lower bound for mu
_MU_LO_TWEEDIE = 1e-3           # Tweedie lower bound
_MU_HI_TWEEDIE = 1e4            # Tweedie upper bound
_MU_LO_INVGAUSS = 1e-10         # Inverse Gaussian lower bound (float64)
_MU_LO_INVGAUSS_F32 = 1e-6      # Inverse Gaussian lower bound (float32)
_MU_HI_INVGAUSS = 1e6           # Inverse Gaussian upper bound
_MU_LO_NB = 1e-300              # Negative binomial lower bound

# Default loss parameters (must match loss object defaults)
_NB_ALPHA_DEFAULT = 1.0         # NegativeBinomialLoss default alpha
_TWEEDIE_POWER_DEFAULT = 1.5    # TweedieLoss default power

# ---------------------------------------------------------------------------
# CV solver tuning constants
# ---------------------------------------------------------------------------

# Eigenvalue floor (prevents division by zero in Lipschitz computation)
_EIGVAL_FLOOR = 1e-15

# FISTA iteration caps for CV (lower than full fit to keep CV fast)
_FISTA_MAX_ITER_CV = 400        # Default max FISTA iterations per alpha in CV
_FISTA_MAX_ITER_CV_SMALL = 600  # For small problems (n*p < _SMALL_PROBLEM_THRESHOLD)

# Convergence check intervals (sync cost vs responsiveness tradeoff)
_CONV_INTERVAL_CV_DEFAULT = 200 # Default convergence check interval
_CONV_INTERVAL_CV_TIGHT = 30   # Tighter interval for first few alphas
_CONV_INTERVAL_CV_FOLD = 50    # Per-fold convergence interval
_CONV_INTERVAL_CV_PATH = 25    # Path-based convergence interval
_CONV_INTERVAL_CV_NUMPY = 10   # Numpy path (no sync cost)

# Problem size thresholds
_SMALL_PROBLEM_THRESHOLD = 200_000   # n*p below this = "small problem"
_GPU_BREAK_EVEN_THRESHOLD = 100_000_000  # CV work below this = CPU faster

# IRLS deviance tolerance constants
_IRLS_DEV_TOL_REL = 1e-10      # Relative deviance tolerance
_IRLS_DEV_TOL_ABS = 1e-6       # Absolute deviance tolerance floor


class ApproximateCVWarning(UserWarning):
    """Warning emitted when approximate two-stage CV screening is enabled."""


def _cv_exception_is_infrastructure_failure(exc) -> bool:
    """Return whether a CV exception must never be converted to fallback data.

    Candidate-level numerical failures may be represented by ``NaN`` or routed
    to a slower implementation. Hardware/runtime failures must remain visible,
    otherwise CV can silently continue after CUDA OOM, device mismatch, illegal
    memory access, or an indexing/programming error.
    """
    if isinstance(exc, MemoryError):
        return True
    exc_type = type(exc)
    type_text = f"{exc_type.__module__}.{exc_type.__name__}".lower()
    if "outofmemory" in type_text or "out_of_memory" in type_text:
        return True
    message = str(exc).lower()
    return any(
        marker in message
        for marker in (
            "out of memory",
            "cuda error",
            "hip error",
            "device-side assert",
            "illegal memory access",
            "invalid device ordinal",
            "expected all tensors to be on the same device",
            "device mismatch",
            "index out of range",
            "cublas",
            "cudnn",
            "nvrtc",
        )
    )


def _raise_cv_infrastructure_failure(exc) -> None:
    """Re-raise explicit hardware/runtime failures."""
    if _cv_exception_is_infrastructure_failure(exc):
        raise exc


def _cv_candidate_failure_is_recoverable(exc) -> bool:
    """Return whether one alpha may be marked failed without hiding a bug."""
    return isinstance(
        exc, (FloatingPointError, OverflowError, np.linalg.LinAlgError)
    ) or _linalg_exception_is_rank_failure(exc)


def _cv_path_failure_is_recoverable(exc) -> bool:
    """Return whether an optimized path may fall back to a slower path."""
    return isinstance(exc, NotImplementedError) or _cv_candidate_failure_is_recoverable(exc)


def _cv_loss_evaluation_failure_is_recoverable(exc) -> bool:
    """Return whether validation scoring may try an equivalent evaluator."""
    return isinstance(
        exc,
        (
            NotImplementedError,
            FloatingPointError,
            OverflowError,
            np.linalg.LinAlgError,
        ),
    ) or _linalg_exception_is_rank_failure(exc)


def _raise_unless_recoverable_cv_loss_failure(exc) -> None:
    if not _cv_loss_evaluation_failure_is_recoverable(exc):
        raise exc


def _raise_unless_recoverable_cv_candidate_failure(exc) -> None:
    if not _cv_candidate_failure_is_recoverable(exc):
        raise exc


def _raise_unless_recoverable_cv_path_failure(exc) -> None:
    if not _cv_path_failure_is_recoverable(exc):
        raise exc


def _weighted_mse_fallback(y_true, y_pred, sample_weight=None) -> float:
    """Squared-error-only emergency evaluator preserving validation weights."""
    residual_sq = (np.asarray(y_true, dtype=np.float64).ravel() -
                   np.asarray(y_pred, dtype=np.float64).ravel()) ** 2
    if sample_weight is None:
        return float(np.mean(residual_sq))
    weights = np.asarray(_to_numpy(sample_weight), dtype=np.float64).ravel()
    if weights.shape != residual_sq.shape:
        raise ValueError("validation sample_weight must match validation rows")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0):
        raise ValueError("validation sample_weight must be finite and non-negative")
    total = float(np.sum(weights))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("validation sample_weight must have a finite positive sum")
    return float(np.dot(weights, residual_sq) / total)


def _is_squared_error_loss_name(loss_name) -> bool:
    return str(loss_name).lower() in ("squared_error", "gaussian", "normal")


def _cv_lipschitz_failure_is_recoverable(exc) -> bool:
    """Return whether an optional Lipschitz hint may defer to the solver."""
    return isinstance(
        exc,
        (NotImplementedError, FloatingPointError, OverflowError, np.linalg.LinAlgError),
    ) or _linalg_exception_is_rank_failure(exc)


def _cv_alpha_grid_failure_is_recoverable(exc) -> bool:
    """Allow default alpha fallback only for genuine numerical failures."""
    return isinstance(
        exc,
        (FloatingPointError, OverflowError, np.linalg.LinAlgError),
    ) or _linalg_exception_is_rank_failure(exc)


def _is_uniform_weight(sample_weight) -> bool:
    """Check uniformity on the current backend and synchronize one boolean."""
    if sample_weight is None:
        return True
    module = type(sample_weight).__module__
    if module.startswith("torch"):
        import torch

        values = sample_weight.reshape(-1)
        if int(values.numel()) == 0:
            return True
        uniform = (
            torch.allclose(values, values[0])
            if torch.is_floating_point(values)
            else torch.all(values == values[0])
        )
        return bool(uniform.item() if hasattr(uniform, "item") else uniform)
    if module.startswith("cupy"):
        import cupy as cp

        values = sample_weight.reshape(-1)
        if int(values.size) == 0:
            return True
        uniform = (
            cp.allclose(values, values[0])
            if getattr(values.dtype, "kind", "") == "f"
            else cp.all(values == values[0])
        )
        return bool(uniform.item())
    values = np.asarray(sample_weight).reshape(-1)
    return not values.size or bool(np.allclose(values, values[0]))


def _device_to_name(device):
    if isinstance(device, Device):
        return device.value
    return str(device).lower()


def _uses_quantile_async_sparse_fista(
    loss_name,
    penalty_name,
    device_name,
    solver_name,
) -> bool:
    """Return whether an internal Quantile CV child should use async FISTA."""
    return (
        str(loss_name).lower() == "quantile"
        and str(penalty_name).lower()
        in ("l1", "elasticnet", "en", "adaptive_l1", "adaptive_lasso")
        and _device_to_name(device_name) in ("cuda", "torch")
        and str(solver_name).lower() == "fista"
    )


def _should_build_squared_error_cv_cache(loss_name, penalty_name, solver_name, device_name):
    """Return whether the general CV fallback can consume a Gram cache."""
    if str(loss_name).lower() != "squared_error":
        return False
    if str(device_name).lower() not in ("cuda", "torch"):
        return False
    penalty_name = str(penalty_name).lower()
    solver_name = str(solver_name).lower()
    # The default GPU Ridge route is Newton and does not read _cv_cache.
    # Explicit exact Ridge and sparse squared-error paths do consume it.
    return not (penalty_name == "l2" and solver_name != "exact")


def _validate_scalar_cv_folds(folds, n_samples):
    """Validate custom scalar-response folds before any CV numerical work."""
    folds = list(folds)
    if not folds:
        raise ValueError("cv_splits must contain at least one fold")

    normalized = []
    for fold_idx, pair in enumerate(folds):
        if not isinstance(pair, (tuple, list)) or len(pair) != 2:
            raise ValueError(
                f"cv_splits fold {fold_idx} must be a (train, validation) pair"
            )
        train = _coerce_cv_indices(pair[0], fold_idx=fold_idx, name="train")
        validation = _coerce_cv_indices(
            pair[1], fold_idx=fold_idx, name="validation"
        )
        if train.size == 0 or validation.size == 0:
            raise ValueError("CV train and validation folds must be non-empty")
        if (
            np.unique(train).size != train.size
            or np.unique(validation).size != validation.size
        ):
            raise ValueError("CV fold indices must not contain duplicates")
        if (
            np.any(train < 0)
            or np.any(validation < 0)
            or np.any(train >= n_samples)
            or np.any(validation >= n_samples)
        ):
            raise ValueError("CV fold indices are out of bounds")
        if np.intersect1d(train, validation).size:
            raise ValueError("CV train and validation folds must be disjoint")
        normalized.append((train, validation))
    return normalized


def _validate_cv_fold_weight_mass(sample_weight, folds):
    """Require positive analytic-weight mass in every train/validation fold."""
    if sample_weight is None:
        return
    for fold_idx, (train_idx, validation_idx) in enumerate(folds):
        for name, idx in (("train", train_idx), ("validation", validation_idx)):
            fold_weight = _slice_rows(sample_weight, idx)
            module = type(fold_weight).__module__
            if module.startswith("torch"):
                total = float(fold_weight.sum().item())
            elif module.startswith("cupy"):
                total = float(fold_weight.sum().item())
            else:
                total = float(np.sum(fold_weight))
            if not np.isfinite(total) or total <= 0.0:
                raise ValueError(
                    "sample_weight must have a finite positive sum in every "
                    f"CV train and validation fold; fold {fold_idx} {name} "
                    "weight mass is not positive"
                )


def _slice_rows(arr, idx):
    """Slice rows with backend-native indices when arr lives on GPU."""
    mod = type(arr).__module__
    if mod.startswith("cupy"):
        import cupy as cp
        return arr[cp.asarray(idx)]
    if mod.startswith("torch"):
        import torch
        return arr[torch.as_tensor(idx, dtype=torch.long, device=arr.device)]
    try:
        return arr[idx]
    except TypeError:
        return np.asarray(arr)[idx]


def _finite_column_mean(scores):
    """Return per-candidate means without emitting empty-slice warnings."""
    scores = np.asarray(scores, dtype=np.float64)
    present = ~np.isnan(scores)
    counts = np.sum(present, axis=0)
    totals = np.sum(np.where(present, scores, 0.0), axis=0)
    means = np.full(scores.shape[1], np.nan, dtype=np.float64)
    np.divide(totals, counts, out=means, where=counts > 0)
    return means


def _lower_empirical_quantile_numpy(y, tau):
    """Return the lower empirical Quantile/check-loss intercept minimizer."""
    y_sorted = np.sort(np.asarray(y, dtype=np.float64), kind="stable")
    if y_sorted.size == 0:
        raise ValueError("Quantile response must be non-empty")
    index = int(np.ceil(float(tau) * y_sorted.size)) - 1
    index = min(max(index, 0), y_sorted.size - 1)
    return float(y_sorted[index])


def _weighted_lower_quantile_numpy(y, sample_weight, tau):
    """Deterministic lower weighted empirical quantile for Quantile CV grids."""
    order = np.argsort(y, kind="stable")
    y_sorted = np.asarray(y, dtype=np.float64)[order]
    w_sorted = np.asarray(sample_weight, dtype=np.float64)[order]
    cumulative = np.cumsum(w_sorted)
    cutoff = float(tau) * float(np.sum(w_sorted))
    index = int(np.searchsorted(cumulative, cutoff, side="left"))
    index = min(index, y_sorted.size - 1)
    return float(y_sorted[index])


def _quantile_zero_score(X, y, tau, sample_weight=None):
    """Return the objective-aligned slope score at the intercept-only model."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64).reshape(-1)
    n = int(X.shape[0])

    from statgpu.solvers._quantile_continuation import (
        quantile_balanced_subgradient,
    )

    if sample_weight is None:
        intercept = _lower_empirical_quantile_numpy(y, tau)
        residual = y - intercept
        psi = quantile_balanced_subgradient(residual, tau)
        return X.T @ psi / float(n)

    weights = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    total = float(np.sum(weights))
    # Exactly equal weights define the unweighted objective up to scale.
    if bool(np.all(weights == weights[0])):
        intercept = _lower_empirical_quantile_numpy(y, tau)
        residual = y - intercept
        psi = quantile_balanced_subgradient(residual, tau)
        return X.T @ psi / float(n)

    intercept = _weighted_lower_quantile_numpy(y, weights, tau)
    residual = y - intercept
    psi = quantile_balanced_subgradient(
        residual,
        tau,
        sample_weight=weights,
    )
    return X.T @ (weights * psi) / total


def _penalty_alpha_max_from_score(score, penalty, penalty_kwargs):
    """Map a Quantile zero-model score to the penalty's public alpha scale."""
    penalty_name = str(getattr(penalty, "name", penalty)).lower().strip()
    needs_object = penalty_name in {
        "adaptive_l1", "adaptive_lasso",
        "group_lasso", "gl", "adaptive_group_lasso",
        "group_scad", "gscad", "group_mcp", "gmcp",
    }

    penalty_obj = penalty if not isinstance(penalty, str) else None
    if penalty_obj is None and needs_object and penalty_name != "adaptive_group_lasso":
        from statgpu.penalties import get_penalty

        kwargs = dict(penalty_kwargs or {})
        kwargs["alpha"] = 1.0
        penalty_obj = get_penalty(penalty_name, **kwargs)

    from statgpu.solvers._quantile_continuation import (
        quantile_penalty_alpha_start,
    )

    return quantile_penalty_alpha_start(
        np.asarray(score, dtype=np.float64).reshape(-1),
        penalty_obj,
    )


def _coerce_scalar_alpha_grid_values(alpha_grid):
    """Return float64 grid values without hiding malformed element types."""
    if isinstance(alpha_grid, (list, tuple)):
        # Object dtype preserves mixed Python element types. A normal
        # ``np.asarray`` would silently promote True to 1.0 and numeric text
        # to strings before the public validator can reject either contract.
        raw = np.asarray(alpha_grid, dtype=object)
    else:
        raw = np.asarray(_to_numpy(alpha_grid))

    if raw.ndim != 1:
        raise ValueError("alpha_grid must be a one-dimensional array")

    kind = raw.dtype.kind
    if kind == "b":
        raise ValueError(
            "alpha_grid must contain real numeric values, not booleans"
        )
    if kind == "c":
        raise ValueError("alpha_grid must contain real numeric values")
    if kind in ("S", "U"):
        raise ValueError(
            "alpha_grid must contain real numeric values, not strings or bytes"
        )

    if kind == "O":
        grid = np.empty(raw.size, dtype=np.float64)
        for index, value in enumerate(raw):
            if isinstance(value, (bool, np.bool_)):
                raise ValueError(
                    "alpha_grid must contain real numeric values, not booleans"
                )
            if isinstance(value, (str, bytes, np.str_, np.bytes_)):
                raise ValueError(
                    "alpha_grid must contain real numeric values, not strings "
                    "or bytes"
                )
            value_array = np.asarray(value)
            if value_array.ndim != 0:
                raise ValueError(
                    "alpha_grid must contain scalar real numeric values"
                )
            value_kind = value_array.dtype.kind
            if value_kind == "b":
                raise ValueError(
                    "alpha_grid must contain real numeric values, not booleans"
                )
            if value_kind == "c" or np.iscomplexobj(value):
                raise ValueError("alpha_grid must contain real numeric values")
            if value_kind in ("S", "U"):
                raise ValueError(
                    "alpha_grid must contain real numeric values, not strings "
                    "or bytes"
                )
            try:
                grid[index] = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(
                    "alpha_grid must contain real numeric values"
                ) from exc
        return grid

    if kind not in ("i", "u", "f"):
        raise ValueError("alpha_grid must contain real numeric values")
    return np.asarray(raw, dtype=np.float64)


def _normalize_scalar_alpha_grid(alpha_grid, *, penalty_name):
    """Validate and filter a user scalar-response CV alpha grid.

    Scalar-response CV searches strictly positive regularization strengths.
    Invalid scalar values are filtered for compatibility with the dedicated
    scalar CV estimators. ``None`` signals that the caller must generate the
    default grid because the supplied grid was empty or fully filtered.
    """
    grid = _coerce_scalar_alpha_grid_values(alpha_grid)
    valid = np.isfinite(grid) & (grid > 0.0)
    n_invalid = int(grid.size - np.count_nonzero(valid))
    penalty_label = str(penalty_name).lower().strip()
    if grid.size == 0 or not np.any(valid):
        warnings.warn(
            "The scalar-response alpha_grid was empty or contained no finite "
            "positive values; using the automatically generated default grid. "
            f"The {penalty_label} CV path searches alpha > 0.",
            RuntimeWarning,
            stacklevel=3,
        )
        return None
    if n_invalid:
        warnings.warn(
            f"Filtered {n_invalid} non-positive or non-finite alpha_grid "
            f"value(s); the scalar-response {penalty_label} CV path searches "
            "alpha > 0.",
            RuntimeWarning,
            stacklevel=3,
        )
    return grid[valid]


def _validate_final_scalar_alpha_grid(alpha_grid):
    """Require a generated or filtered scalar grid to be usable by CV."""
    grid = np.asarray(alpha_grid, dtype=np.float64)
    if (
        grid.ndim != 1
        or grid.size == 0
        or not np.all(np.isfinite(grid))
        or np.any(grid <= 0.0)
    ):
        raise ValueError(
            "scalar-response alpha grid generation must produce a non-empty "
            "one-dimensional array of finite positive values"
        )
    return grid


def _nanargmin_prefer_larger_alpha(scores, alpha_grid, rel_tol=1e-10, abs_tol=1e-12):
    """Select min score with deterministic tie-break toward stronger regularization."""
    scores = np.asarray(scores, dtype=np.float64)
    alpha_grid = np.asarray(alpha_grid, dtype=np.float64)
    finite = np.isfinite(scores)
    if not np.any(finite):
        # A selected alpha must have finite validation evidence.
        raise RuntimeError(
            "Cross-validation produced no finite candidate score; no "
            "regularization parameter was selected."
        )
    best = float(np.nanmin(scores))
    tol = max(float(abs_tol), abs(best) * float(rel_tol))
    candidates = np.flatnonzero(finite & (scores <= best + tol))
    return int(candidates[np.argmax(alpha_grid[candidates])])


def _two_stage_candidate_mask(scores, refine_top_k=3):
    """Return alpha candidates to strictly refine after approximate screening."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n_scores = scores.size
    mask = np.zeros(n_scores, dtype=bool)
    finite = np.isfinite(scores)
    if n_scores == 0:
        return mask
    if not np.any(finite):
        warnings.warn("All approximate CV scores are NaN; refining all candidates.", stacklevel=2)
        mask[:] = True
        return mask

    # Endpoint alphas are common optima on flat or monotone CV curves. Always
    # refine them so approximate screening cannot drop boundary solutions.
    mask[0] = True
    mask[-1] = True

    k = min(max(1, int(refine_top_k)), int(np.count_nonzero(finite)))
    ranked = np.argsort(np.where(finite, scores, np.inf))[:k]
    for idx in ranked:
        lo = max(0, int(idx) - 1)
        hi = min(n_scores, int(idx) + 2)
        mask[lo:hi] = True

    best = float(np.nanmin(scores))
    near_tol = max(abs(best) * 0.005, 1e-6)
    mask |= finite & (scores <= best + near_tol)
    return mask


# ---------------------------------------------------------------------------
# Per-sample loss function for squared_error (unique signature: needs X_design)
# ---------------------------------------------------------------------------
def _ps_squared_error(eta, y, X_design=None, coef_with_intercept=None, **_):
    return (y - X_design @ coef_with_intercept) ** 2


def _val_quantile(eta, y, **kwargs):
    """Per-sample quantile (pinball) loss for CV evaluation."""
    q = kwargs.get("quantile", 0.5)
    u = y - eta
    return np.where(u >= 0, q * u, (q - 1.0) * u)


def _val_huber(eta, y, **kwargs):
    """Per-sample Huber loss for CV evaluation."""
    delta = kwargs.get("delta", 1.35)
    u = y - eta
    abs_u = np.abs(u)
    return np.where(abs_u <= delta, 0.5 * u * u, delta * (abs_u - 0.5 * delta))


def _val_bisquare(eta, y, **kwargs):
    """Per-sample bisquare (Tukey biweight) loss for CV evaluation."""
    delta = kwargs.get("delta", 4.685)
    u = y - eta
    t = u / delta
    abs_t = np.abs(t)
    in_range = abs_t <= 1.0
    one_minus_t2 = np.maximum(1.0 - t * t, 0.0)
    return in_range * (delta * delta / 6.0) * (1.0 - one_minus_t2 ** 3) + (~in_range) * (delta * delta / 6.0)


def _val_fair(eta, y, **kwargs):
    """Per-sample Fair loss for CV evaluation."""
    delta = kwargs.get("delta", 1.35)
    u = y - eta
    t = np.abs(u) / delta
    return delta * delta * (t - np.log(1.0 + t))


# loss_name -> (per_sample_fn, uses_design)
# uses_design=True: fn needs X_design and coef_with_intercept (squared_error)
# uses_design=False: fn uses eta directly (all GLM losses)
# Populated below after the loss formula registry functions are defined.
_LOSS_EVAL_DISPATCH = {}


def _weighted_mean(per_sample, sw):
    """Compute weighted or unweighted mean of per-sample values."""
    if sw is not None:
        w_sum = float(np.sum(sw))
        if not np.isfinite(w_sum) or w_sum <= 0.0:
            raise ValueError(
                "sample_weight must have a finite positive sum in each CV validation fold"
            )
        return float(np.dot(sw, per_sample) / w_sum)
    return float(np.mean(per_sample))


def _evaluate_loss_numpy(loss_name, loss_fn, X_val_np, y_val_np, coef_np, intercept, fit_intercept, sample_weight=None):
    """Backend-independent validation loss in float64 numpy.

    When sample_weight is provided, returns weighted mean loss.
    """
    coef_np = np.asarray(coef_np, dtype=np.float64).ravel()
    sw = np.asarray(sample_weight, dtype=np.float64).ravel() if sample_weight is not None else None

    entry = _LOSS_EVAL_DISPATCH.get(loss_name)
    if entry is not None:
        # Resolve loss-specific parameters from loss_fn object
        _loss_params = {}
        if loss_name == "negative_binomial":
            _loss_params["alpha"] = float(getattr(loss_fn, "alpha", _NB_ALPHA_DEFAULT))
        elif loss_name == "tweedie":
            _loss_params["power"] = float(getattr(loss_fn, "power", _TWEEDIE_POWER_DEFAULT))
        elif loss_name == "quantile":
            _loss_params["quantile"] = float(getattr(loss_fn, "_tau", getattr(loss_fn, "quantile", 0.5)))
        elif loss_name in ("huber", "fair"):
            _loss_params["delta"] = float(getattr(loss_fn, "delta", 1.35))
        elif loss_name == "bisquare":
            _loss_params["delta"] = float(getattr(loss_fn, "delta", 4.685))

        per_sample_fn, uses_design = entry
        if uses_design:
            n_val = X_val_np.shape[0]
            if fit_intercept:
                X_design = np.column_stack([np.ones(n_val), X_val_np])
                coef_with_intercept = np.concatenate([[float(intercept)], coef_np])
            else:
                X_design = X_val_np
                coef_with_intercept = coef_np
            eta = X_val_np @ coef_np + (float(intercept) if fit_intercept else 0.0)
            per_sample = per_sample_fn(eta, y_val_np, X_design=X_design, coef_with_intercept=coef_with_intercept, **_loss_params)
        else:
            eta = X_val_np @ coef_np + (float(intercept) if fit_intercept else 0.0)
            per_sample = per_sample_fn(eta, y_val_np, **_loss_params)
        return _weighted_mean(per_sample, sw)

    # Fallback for unknown loss types
    n_val = X_val_np.shape[0]
    if fit_intercept:
        X_design = np.column_stack([np.ones(n_val), X_val_np])
        coef_with_intercept = np.concatenate([[float(intercept)], coef_np])
    else:
        X_design = X_val_np
        coef_with_intercept = coef_np
    # Unknown/custom losses use the same public LossBase contract as the
    # optimized dispatch table, including analytic validation weights.
    return float(
        loss_fn.value(
            X_design,
            y_val_np,
            coef_with_intercept,
            sample_weight=sw,
        )
    )


def _ridge_eig_batch(X_train_np, y_train_np, X_val_np, y_val_np, alphas_np):
    """Batch Ridge solve via eigendecomposition on numpy.

    Returns (mse_array, coefs_matrix, intercepts_array).
    All computation in float64 numpy for maximum precision.
    """
    n, p = X_train_np.shape
    n_alphas = len(alphas_np)

    X_mean = np.mean(X_train_np, axis=0)
    y_mean = np.mean(y_train_np)
    Xc = X_train_np - X_mean
    yc = y_train_np - y_mean

    XtX = Xc.T @ Xc
    eigvals, Q = np.linalg.eigh(XtX)
    eigvals = np.maximum(eigvals, _EIGVAL_FLOOR)

    QtXty = Q.T @ (Xc.T @ yc)
    n_alpha = n * alphas_np
    inv_diag = 1.0 / (eigvals[:, None] + n_alpha[None, :])
    coefs = Q @ (inv_diag * QtXty[:, None])
    intercepts = y_mean - X_mean @ coefs

    # Predict: X_val @ coef + intercept (intercept already includes -X_mean @ coef)
    y_pred = X_val_np @ coefs + intercepts[None, :]
    mse = np.mean((y_val_np[:, None] - y_pred) ** 2, axis=0)

    return mse, coefs, intercepts


def _ridge_eig_single(X_train_np, y_train_np, alpha, sample_weight=None):
    """Single Ridge solve via eigendecomposition. Returns (coef, intercept).

    When sample_weight is provided, uses weighted centering and weighted
    normal equations: X'WX coef = X'Wy, solved via eigendecomposition of
    X'WX. Same O(p³) cost as unweighted path.
    """
    n, p = X_train_np.shape
    if sample_weight is not None:
        w = np.asarray(sample_weight, dtype=np.float64).ravel()
        w_sum = w.sum()
        X_mean = np.average(X_train_np, axis=0, weights=w)
        y_mean = float(np.average(y_train_np, weights=w))
        Xc = X_train_np - X_mean
        yc = y_train_np - y_mean
        # Weighted normal equations: Xc' diag(w) Xc
        W_sqrt_Xc = Xc * np.sqrt(w)[:, None]
        XtWX = W_sqrt_Xc.T @ W_sqrt_Xc
        XtWy = (Xc * w[:, None]).T @ yc
        eigvals, Q = np.linalg.eigh(XtWX)
        eigvals = np.maximum(eigvals, _EIGVAL_FLOOR)
        QtXtWy = Q.T @ XtWy
        inv_diag = 1.0 / (eigvals + w_sum * alpha)
        coef = Q @ (inv_diag * QtXtWy)
        intercept = float(y_mean - X_mean @ coef)
        return coef, intercept
    X_mean = np.mean(X_train_np, axis=0)
    y_mean = np.mean(y_train_np)
    Xc = X_train_np - X_mean
    yc = y_train_np - y_mean

    XtX = Xc.T @ Xc
    eigvals, Q = np.linalg.eigh(XtX)
    eigvals = np.maximum(eigvals, _EIGVAL_FLOOR)

    QtXty = Q.T @ (Xc.T @ yc)
    inv_diag = 1.0 / (eigvals + n * alpha)
    coef = Q @ (inv_diag * QtXty)
    intercept = float(y_mean - X_mean @ coef)
    return coef, intercept



def _ridge_eig_single_backend(X, y, alpha, backend, sample_weight=None):
    """Solve the centered Ridge refit on the resolved numerical backend.

    The objective is mean squared error / 2 + alpha * ||coef||² / 2,
    with analytic weights normalized by their sum and an unpenalized intercept.
    Only the final public coefficients/intercept may be copied to the host by
    the caller. Explicit accelerator requests are resolved before this helper;
    numerical failures propagate rather than substituting a CPU solve.
    """
    X = backend.asarray(X, dtype=backend.float64)
    y = backend.asarray(y, dtype=backend.float64).reshape(-1)
    if backend.name == "numpy":
        weights = (None if sample_weight is None else
                   backend.asarray(sample_weight, dtype=backend.float64).reshape(-1))
        return _ridge_eig_single(X, y, alpha, sample_weight=weights)

    if sample_weight is None:
        mass = int(X.shape[0])
        X_mean = backend.mean(X, axis=0)
        y_mean = backend.mean(y)
        Xc, yc = X - X_mean, y - y_mean
        gram = Xc.T @ Xc
        cross = Xc.T @ yc
    else:
        weights = backend.asarray(sample_weight, dtype=backend.float64).reshape(-1)
        mass = backend.sum(weights)
        X_mean = backend.sum(X * weights[:, None], axis=0) / mass
        y_mean = backend.sum(y * weights) / mass
        Xc, yc = X - X_mean, y - y_mean
        weighted_X = Xc * backend.sqrt(weights)[:, None]
        gram = weighted_X.T @ weighted_X
        cross = (Xc * weights[:, None]).T @ yc

    eigvals, vectors = backend.eigh(gram)
    eigvals = backend.maximum(eigvals, _EIGVAL_FLOOR)
    coef = vectors @ ((vectors.T @ cross) / (eigvals + mass * alpha))
    intercept = y_mean - X_mean @ coef
    return coef, intercept


def _backend_name_for_cv_device(device):
    name = _device_to_name(device)
    if name == "cuda":
        return "cupy"
    if name == "torch":
        return "torch"
    return "numpy"


def _logistic_sparse_effective_max_iter(max_iter, device, penalty_name, refit=False):
    backend = _backend_name_for_cv_device(device)
    penalty_name = str(penalty_name).lower()
    if backend in ("cupy", "torch") and not refit:
        if penalty_name == "l1":
            return min(int(max_iter), _FISTA_MAX_ITER_CV)
        if penalty_name in ("elasticnet", "en"):
            return min(int(max_iter), _FISTA_MAX_ITER_CV_SMALL)
    return int(max_iter)


def _glm_cv_effective_max_iter(max_iter, loss_name, penalty_name, device, refit=False):
    """CV-only iteration caps for GPU paths whose alpha ranking stabilizes early."""
    backend = _backend_name_for_cv_device(device)
    loss_name = str(loss_name).lower()
    penalty_name = str(penalty_name).lower()
    if backend in ("cupy", "torch") and not refit:
        if loss_name == "tweedie" and penalty_name in ("l1", "elasticnet", "en"):
            return min(int(max_iter), 200)
    if backend == "cupy" and not refit:
        if loss_name == "negative_binomial" and penalty_name == "l2":
            return min(int(max_iter), 30)
    return int(max_iter)


def _to_backend_float64(arr, backend):
    if backend == "cupy":
        import cupy as cp
        return cp.asarray(arr, dtype=cp.float64)
    if backend == "torch":
        import torch
        if isinstance(arr, torch.Tensor):
            # Preserve existing device, just cast dtype
            return arr.to(dtype=torch.float64)
        # Numpy -> torch on current CUDA device
        _dev = f"cuda:{torch.cuda.current_device()}" if torch.cuda.is_available() else "cpu"
        return torch.as_tensor(np.asarray(arr, dtype=np.float64), dtype=torch.float64, device=_dev)
    return np.asarray(arr, dtype=np.float64)


# ---------------------------------------------------------------------------
# Unified fold-batched CV framework
# ---------------------------------------------------------------------------

def _fb_ones(shape, dtype, is_torch, device=None):
    """Create ones tensor on the appropriate backend."""
    if is_torch:
        import torch
        return torch.ones(shape, dtype=dtype, device=device)
    import cupy as cp
    return cp.ones(shape, dtype=dtype)


def _fb_zeros(shape, dtype, is_torch, device=None):
    """Create zeros tensor on the appropriate backend."""
    if is_torch:
        import torch
        return torch.zeros(shape, dtype=dtype, device=device)
    import cupy as cp
    return cp.zeros(shape, dtype=dtype)


def _fb_as_tensor(arr, is_torch, device=None):
    """Convert numpy array to int64 backend tensor (for index arrays)."""
    arr_i64 = np.asarray(arr, dtype=np.int64)
    if is_torch:
        import torch
        return torch.as_tensor(arr_i64, dtype=torch.long, device=device)
    import cupy as cp
    return cp.asarray(arr_i64)


def _fb_copy(x, is_torch):
    """Copy a backend tensor."""
    return x.clone() if is_torch else x.copy()


def _fb_cat(tensors, is_torch, dim=1):
    """Concatenate tensors along dim."""
    if is_torch:
        import torch
        return torch.cat(tensors, dim=dim)
    import cupy as cp
    return cp.concatenate(tensors, axis=dim)


def _fb_sum(x, is_torch, axis=0, keepdims=False):
    """Sum along axis."""
    if is_torch:
        return x.sum(dim=axis, keepdim=keepdims)
    return x.sum(axis=axis, keepdims=keepdims)


def _fb_stack(arrays, is_torch, dim=1):
    """Stack arrays along dim."""
    if is_torch:
        import torch
        return torch.stack(arrays, dim=dim)
    import cupy as cp
    return cp.stack(arrays, axis=dim)


def _fold_batch_lipschitz_logistic(X_aug, y_train, n_train, is_torch):
    eig_max = _max_eigval_power(X_aug.T @ X_aug)
    return max(eig_max / (4.0 * max(n_train, 1)), 1e-12)


def _fold_batch_lipschitz_exp_link(X_aug, y_train, n_train, is_torch):
    """Lipschitz for log-link GLMs (Poisson, Gamma, NB, InvGauss, Tweedie).
    Uses y-scaling: max(1, y_mean, sqrt(y_mean * y_max))."""
    eig_max = _max_eigval_power(X_aug.T @ X_aug)
    if is_torch:
        import torch
        y_mean = float(y_train.mean().item())
        y_max = float(y_train.max().item())
    else:
        import cupy as cp
        y_mean = float(y_train.mean())
        y_max = float(y_train.max())
    y_scale = max(1.0, y_mean, np.sqrt(y_mean * max(y_max, 1e-10)))
    return max(eig_max / max(n_train, 1), 1e-12) * y_scale


def _fold_batch_lipschitz_gamma(X_aug, y_train, n_train, is_torch):
    """Lipschitz for Gamma log-link: eig_max(X'X)/n * max(y/y_mean).

    Differs from _fold_batch_lipschitz_exp_link because Gamma's Hessian
    weights are y/mu (not mu), so scaling uses y-ratio instead of y-moment.
    """
    eig_max = _max_eigval_power(X_aug.T @ X_aug)
    if is_torch:
        import torch
        y_mean = float(y_train.mean().item())
        y_ratio_max = float((y_train / y_mean).max().item()) if y_mean > 0 else 1.0
    else:
        import cupy as cp
        y_mean = float(y_train.mean())
        y_ratio_max = float((y_train / y_mean).max()) if y_mean > 0 else 1.0
    return max(eig_max / max(n_train, 1), 1e-12) * max(1.0, y_ratio_max)


# Loss-specific configs: lipschitz_fn and intercept_fn only.
# ---------------------------------------------------------------------------
# Loss formula registry — single source of truth for residual and val_loss
# ---------------------------------------------------------------------------
# Each loss registers (residual_fn, val_loss_fn) that work with any backend
# (numpy/torch/cupy) via elementwise ops. The FISTA hot loop calls these
# instead of inline if/elif chains, eliminating formula duplication.
#
# Signature: fn(eta, y, **params) -> per_sample_loss_or_residual
# `eta` and `y` are backend arrays; `params` carries loss-specific scalars.

# Use backend-agnostic utilities from statgpu.backends._array_ops
# Must be imported before loss function definitions so _res_logistic etc.
# can use _sigmoid and _softplus.
from statgpu.backends._array_ops import (
    _clip as _safe_clip,
    _xp as _get_xp,
    _sigmoid,
    _softplus,
    _abs_sum_dev,
    _device_gt,
    _max_eigval_power,
)


_LOSS_RESIDUAL_FNS = {}
_LOSS_VALLOSS_FNS = {}

def _register_loss_fns(loss_name, residual_fn, val_loss_fn):
    """Register per-sample residual (gradient) and validation loss functions for a loss."""
    _LOSS_RESIDUAL_FNS[loss_name] = residual_fn
    _LOSS_VALLOSS_FNS[loss_name] = val_loss_fn

# --- Logistic ---
def _res_logistic(eta, y, **_):
    # Gradient of logistic loss: sigmoid(eta) - y
    return _sigmoid(eta) - y

def _val_logistic(eta, y, **_):
    # Logistic loss: -y*eta + softplus(eta)
    return -y * eta + _softplus(eta)

# --- Poisson ---
def _res_poisson(eta, y, **_):
    # Gradient of Poisson loss: d/deta [mu - y*log(mu)] = mu - y
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    return mu_c - y

def _val_poisson(eta, y, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    return mu_c - y * xp.log(mu_c)

# --- Gamma ---
def _res_gamma(eta, y, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    return 1.0 - y / mu_c

def _val_gamma(eta, y, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    return y / mu_c + xp.log(mu_c)

# --- Inverse Gaussian ---
def _invgauss_mu_lo(eta):
    dtype = getattr(eta, "dtype", None)
    if dtype is not None and str(dtype) in ("float32", "torch.float32"):
        return _MU_LO_INVGAUSS_F32
    return _MU_LO_INVGAUSS


def _res_invgauss(eta, y, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _invgauss_mu_lo(eta), _MU_HI_INVGAUSS)
    return (mu_c - y) / (mu_c * mu_c)

def _val_invgauss(eta, y, **_):
    # Inverse Gaussian loss: y/(2*mu^2) - 1/mu
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _invgauss_mu_lo(eta), _MU_HI_INVGAUSS)
    return y / (2.0 * mu_c * mu_c) - 1.0 / mu_c

# --- Negative Binomial ---
def _res_nb(eta, y, alpha=_NB_ALPHA_DEFAULT, **_):
    # Gradient of NB loss: d/deta L = (mu - y) / (1 + alpha*mu)
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    return (mu_c - y) / (1.0 + alpha * mu_c)

def _val_nb(eta, y, alpha=_NB_ALPHA_DEFAULT, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_STANDARD, _ETA_CLIP_STANDARD))
    mu_c = _safe_clip(mu, _MU_LO, None)
    one_plus = 1.0 + alpha * mu_c
    return -y * xp.log(mu_c / one_plus) + (1.0 / alpha) * xp.log(one_plus)

# --- Tweedie ---
def _res_tweedie(eta, y, power=_TWEEDIE_POWER_DEFAULT, **_):
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_TWEEDIE, _ETA_CLIP_TWEEDIE))
    mu_c = _safe_clip(mu, _MU_LO_TWEEDIE, _MU_HI_TWEEDIE)
    return xp.exp((1 - power) * xp.log(mu_c)) * (mu_c - y)

def _val_tweedie(eta, y, power=_TWEEDIE_POWER_DEFAULT, **_):
    # Tweedie loss: -y*mu^(1-p)/(1-p) + mu^(2-p)/(2-p)
    # Handle boundary: power=1 (Poisson) and power=2 (Gamma) use log form.
    xp = _get_xp(eta)
    mu = xp.exp(_safe_clip(eta, -_ETA_CLIP_TWEEDIE, _ETA_CLIP_TWEEDIE))
    mu_c = _safe_clip(mu, _MU_LO_TWEEDIE, _MU_HI_TWEEDIE)
    log_mu = xp.log(mu_c)
    d1 = 1.0 - power
    d2 = 2.0 - power
    term1 = -y * xp.exp(d1 * log_mu) / d1 if abs(d1) > 1e-10 else -y * log_mu
    term2 = xp.exp(d2 * log_mu) / d2 if abs(d2) > 1e-10 else log_mu
    return term1 + term2


_register_loss_fns("logistic", _res_logistic, _val_logistic)
_register_loss_fns("poisson", _res_poisson, _val_poisson)
_register_loss_fns("gamma", _res_gamma, _val_gamma)
_register_loss_fns("inverse_gaussian", _res_invgauss, _val_invgauss)
_register_loss_fns("negative_binomial", _res_nb, _val_nb)
_register_loss_fns("tweedie", _res_tweedie, _val_tweedie)


# Populate _LOSS_EVAL_DISPATCH using the backend-agnostic _val_* functions.
# _val_* auto-detect numpy/cupy/torch via _get_xp; _evaluate_loss_numpy
# always passes numpy arrays, so they behave identically to the old _ps_* fns.
_LOSS_EVAL_DISPATCH.update({
    "logistic": (_val_logistic, False),
    "squared_error": (_ps_squared_error, True),
    "poisson": (_val_poisson, False),
    "gamma": (_val_gamma, False),
    "inverse_gaussian": (_val_invgauss, False),
    "negative_binomial": (_val_nb, False),
    "tweedie": (_val_tweedie, False),
    "quantile": (_val_quantile, False),
    "huber": (_val_huber, False),
    "bisquare": (_val_bisquare, False),
    "fair": (_val_fair, False),
    # cox_ph uses loss_fn.value() fallback (needs sorted data/risk sets)
})


# Fold-batch config: Lipschitz function and intercept function per loss.
# Residual and val_loss are handled by the loss formula registry above.
_FOLD_BATCH_CONFIGS = {}


def _logistic_intercept(y_mean, is_torch):
    if is_torch:
        import torch
        y_prob = torch.clamp(y_mean, min=1e-3, max=0.999)
        return torch.log(y_prob) - torch.log(1.0 - y_prob)
    else:
        import cupy as cp
        y_prob = cp.clip(y_mean, 1e-3, 0.999)
        return cp.log(y_prob) - cp.log(1.0 - y_prob)


def _exp_link_intercept(y_mean, is_torch):
    """Intercept for log-link GLMs: log(clamp(y_mean, 1e-3, 100))."""
    if is_torch:
        import torch
        return torch.log(torch.clamp(y_mean, min=1e-3, max=100.0))
    else:
        import cupy as cp
        return cp.log(cp.clip(y_mean, 1e-3, 100.0))


def _identity_link_intercept(y_mean, is_torch):
    """Intercept for identity-link losses: just y_mean."""
    return y_mean


def _fold_batch_lipschitz_identity(X_aug, y_train, n_train, is_torch):
    """Lipschitz for identity-link losses (huber, bisquare, fair, quantile).
    max_eigval(X'X) / n."""
    eig_max = _max_eigval_power(X_aug.T @ X_aug)
    return max(eig_max / max(n_train, 1), 1e-12)


def _register_fold_batch(loss_name, lipschitz_fn, intercept_fn):
    _FOLD_BATCH_CONFIGS[loss_name] = {
        "lipschitz_fn": lipschitz_fn,
        "intercept_fn": intercept_fn,
    }


_register_fold_batch("logistic", _fold_batch_lipschitz_logistic, _logistic_intercept)
_register_fold_batch("poisson", _fold_batch_lipschitz_exp_link, _exp_link_intercept)
_register_fold_batch("gamma", _fold_batch_lipschitz_gamma, _exp_link_intercept)
_register_fold_batch("inverse_gaussian", _fold_batch_lipschitz_exp_link, _exp_link_intercept)
_register_fold_batch("negative_binomial", _fold_batch_lipschitz_exp_link, _exp_link_intercept)
_register_fold_batch("tweedie", _fold_batch_lipschitz_exp_link, _exp_link_intercept)
_register_fold_batch("huber", _fold_batch_lipschitz_identity, _identity_link_intercept)
_register_fold_batch("bisquare", _fold_batch_lipschitz_identity, _identity_link_intercept)
_register_fold_batch("fair", _fold_batch_lipschitz_identity, _identity_link_intercept)
_register_fold_batch("quantile", _fold_batch_lipschitz_identity, _identity_link_intercept)
_register_fold_batch("cox_ph", _fold_batch_lipschitz_exp_link, _exp_link_intercept)


def _glm_sparse_cv_folds(
    X,
    y,
    folds,
    alpha_sorted,
    penalty_name,
    l1_ratio,
    max_iter,
    tol,
    loss_name,
    device_backend,
    sample_weight=None,
    loss_kwargs=None,
):
    """Unified fold-batched sparse GLM CV path for all losses and backends.

    Uses direct torch/cupy API calls (no abstraction layer) for performance
    in the FISTA hot loop.
    """
    cfg = _FOLD_BATCH_CONFIGS.get(loss_name)
    if cfg is None:
        return None

    # Resolve loss-specific parameters: user-specified kwargs override defaults
    _lk = loss_kwargs or {}
    from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name
    _loss_obj = _resolve_loss_name(loss_name, loss_kwargs=_lk)
    _nb_alpha = float(_lk.get('alpha', getattr(_loss_obj, 'alpha', _NB_ALPHA_DEFAULT)))
    _tw_power = float(_lk.get('power', getattr(_loss_obj, 'power', _TWEEDIE_POWER_DEFAULT)))

    is_torch = (device_backend == "torch")
    if is_torch:
        if _backend_name_for_cv_device("torch") != "torch":
            return None
        try:
            import torch
            if not torch.cuda.is_available():
                return None
        except (ImportError, RuntimeError, OSError):
            return None
    else:
        if _backend_name_for_cv_device("cuda") != "cupy":
            return None
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() <= 0:
                return None
        except (ImportError, RuntimeError, OSError):
            return None

    Xb = _to_backend_float64(X, device_backend)
    yb = _to_backend_float64(y, device_backend).reshape(-1)
    alphas = np.asarray(alpha_sorted, dtype=np.float64).ravel()
    penalty_name = str(penalty_name).lower()
    is_enet = penalty_name in ("elasticnet", "en")
    n_samples, n_features = Xb.shape
    n_folds = len(folds)
    if n_folds < 2 or alphas.size == 0:
        return None

    lipschitz_fn = cfg["lipschitz_fn"]
    intercept_fn = cfg["intercept_fn"]

    # --- Build masks and compute per-fold Lipschitz ---
    dev = Xb.device if is_torch else None
    train_mask = _fb_ones((n_samples, n_folds), Xb.dtype, is_torch, dev)
    val_mask = _fb_zeros((n_samples, n_folds), Xb.dtype, is_torch, dev)

    # Sample weight mask: per-fold weights (n_samples, n_folds)
    # Deferred until after the fold loop when train_mask is finalized.
    has_weights = sample_weight is not None
    if has_weights:
        sw_all = _to_backend_float64(sample_weight, device_backend).reshape(-1)

    step_values = []
    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_idx_dev = _fb_as_tensor(train_idx, is_torch, dev)
        val_idx_dev = _fb_as_tensor(val_idx, is_torch, dev)
        train_mask[val_idx_dev, fold_idx] = 0.0
        val_mask[val_idx_dev, fold_idx] = 1.0

        X_train = Xb[train_idx_dev]
        y_train = yb[train_idx_dev]
        ones = _fb_ones((X_train.shape[0], 1), Xb.dtype, is_torch, dev)
        X_aug = _fb_cat([X_train, ones], is_torch)
        n_train = int(X_train.shape[0])
        # For weighted Lipschitz, pass sum(w) as effective n for normalization
        if has_weights:
            sw_fold = sw_all[train_idx_dev]
            sw_col_fold = sw_fold.reshape(-1, 1)
            _xp_sw = _get_xp(sw_col_fold)
            Xw = X_aug * _xp_sw.sqrt(sw_col_fold)
            w_sum_fold = float(sw_fold.sum().item()) if is_torch else float(sw_fold.sum())
            L_loss = lipschitz_fn(Xw, y_train, max(w_sum_fold, 1.0), is_torch)
        else:
            L_loss = lipschitz_fn(X_aug, y_train, n_train, is_torch)
        step_values.append(1.0 / L_loss)

    # Build sw_mask now that train_mask is finalized (val rows are 0)
    if has_weights:
        sw_mask = sw_all.reshape(-1, 1) * train_mask
    else:
        sw_mask = train_mask  # effectively all 1s for train, 0s for val

    # --- Initialize parameters ---
    sw_train_vec = _fb_sum(sw_mask, is_torch, axis=0, keepdims=True).reshape(1, n_folds)
    # Guard against zero-weight folds (would cause division-by-zero)
    if is_torch:
        sw_train_vec = torch.clamp(sw_train_vec, min=1e-10)
    else:
        sw_train_vec = cp.clip(sw_train_vec, 1e-10, None)
    n_val_vec = _fb_sum(val_mask, is_torch, axis=0, keepdims=True).reshape(1, n_folds)
    # Guard against zero-sample validation folds (division-by-zero)
    if is_torch:
        n_val_vec = torch.clamp(n_val_vec, min=1.0)
    else:
        n_val_vec = cp.maximum(n_val_vec, 1.0)
    y_col = yb.reshape(-1, 1)
    # Weighted mean of y per fold
    y_mean = _fb_sum(y_col * sw_mask, is_torch, axis=0, keepdims=True) / sw_train_vec
    intercept = intercept_fn(y_mean, is_torch).reshape(1, n_folds)
    coef = _fb_zeros((n_features, n_folds), Xb.dtype, is_torch, dev)
    if is_torch:
        import torch
        step = torch.as_tensor(step_values, dtype=Xb.dtype, device=dev).reshape(1, n_folds)
    else:
        import cupy as cp
        step = cp.asarray(step_values, dtype=Xb.dtype).reshape(1, n_folds)

    tol_float = float(tol)
    scores_path = []
    iters_path = []

    # Pre-build loss kwargs to avoid dict construction in hot loop
    _loss_kwargs = {}
    if loss_name == "negative_binomial":
        _loss_kwargs["alpha"] = _nb_alpha
    elif loss_name == "tweedie":
        _loss_kwargs["power"] = _tw_power

    # Hoist function lookups outside hot loop (avoid dict lookup per iteration)
    _resid_fn = _LOSS_RESIDUAL_FNS[loss_name]
    _valloss_fn = _LOSS_VALLOSS_FNS[loss_name]

    # Precompute sw_val_mask/sw_val_vec once (val_mask is constant across alphas)
    if has_weights:
        sw_val_mask = sw_all.reshape(-1, 1) * val_mask
        sw_val_vec = _fb_sum(sw_val_mask, is_torch, axis=0, keepdims=True).reshape(1, n_folds)
        sw_val_vec = torch.clamp(sw_val_vec, min=1e-10) if is_torch else cp.clip(sw_val_vec, 1e-10, None)

    # --- FISTA loop over alphas ---
    # y_coef / y_intercept are the extrapolated iterates (standard FISTA notation).
    for alpha in alphas:
        y_coef = _fb_copy(coef, is_torch)
        y_intercept = _fb_copy(intercept, is_torch)
        t_k = 1.0
        if is_torch:
            active = torch.ones((1, n_folds), dtype=torch.bool, device=Xb.device)
            last_iter = torch.zeros((n_folds,), dtype=torch.int64, device=Xb.device)
        else:
            active = cp.ones((1, n_folds), dtype=bool)
            last_iter = cp.zeros((n_folds,), dtype=cp.int64)

        for iteration in range(int(max_iter)):
            coef_old = _fb_copy(coef, is_torch)
            intercept_old = _fb_copy(intercept, is_torch)

            eta = Xb @ y_coef + y_intercept
            # Compute per-sample residual via loss registry.
            # Each loss defines a backend-agnostic residual function.
            resid = _resid_fn(eta, y_col, **_loss_kwargs) * train_mask
            # Weighted gradient: multiply residual by sw_mask (includes train_mask)
            # and divide by sum of weights per fold
            grad_coef = (Xb.T @ (resid * sw_mask)) / sw_train_vec
            grad_intercept = _fb_sum(resid * sw_mask, is_torch, axis=0, keepdims=True) / sw_train_vec

            w = y_coef - step * grad_coef
            if is_enet:
                thresh = float(alpha) * float(l1_ratio) * step
                denom = 1.0 + float(alpha) * (1.0 - float(l1_ratio)) * step
            else:
                thresh = float(alpha) * step
                denom = 1.0
            coef_new = _soft_threshold(w, thresh) / denom
            intercept_new = y_intercept - step * grad_intercept

            coef = torch.where(active, coef_new, coef) if is_torch else cp.where(active, coef_new, coef)
            intercept = torch.where(active, intercept_new, intercept) if is_torch else cp.where(active, intercept_new, intercept)

            beta, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
            y_coef_new = coef + beta * (coef - coef_old)
            y_intercept_new = intercept + beta * (intercept - intercept_old)
            y_coef = torch.where(active, y_coef_new, coef) if is_torch else cp.where(active, y_coef_new, coef)
            y_intercept = torch.where(active, y_intercept_new, intercept) if is_torch else cp.where(active, y_intercept_new, intercept)
            if is_torch:
                last_iter = torch.where(active.reshape(-1), torch.full_like(last_iter, iteration + 1), last_iter)
            else:
                last_iter = cp.where(active.reshape(-1), cp.full_like(last_iter, iteration + 1), last_iter)

            # Check convergence: every iteration for first 20, then every 50
            if iteration < 20 or iteration % 50 == 0:
                if is_torch:
                    delta = torch.sum(torch.abs(coef - coef_old), dim=0, keepdim=True) + torch.abs(intercept - intercept_old)
                else:
                    delta = cp.sum(cp.abs(coef - coef_old), axis=0, keepdims=True) + cp.abs(intercept - intercept_old)
                active = active & (delta >= tol_float)
                _any_active = torch.any(active) if is_torch else cp.any(active)
                if not _to_float_scalar(_any_active):
                    break

        # Validation loss via loss registry (single call, backend-agnostic)
        eta_val = Xb @ coef + intercept
        val_loss = _valloss_fn(eta_val, y_col, **_loss_kwargs) * val_mask
        if has_weights:
            scores_path.append(_fb_sum(val_loss * sw_val_mask, is_torch, axis=0, keepdims=True).reshape(-1) / sw_val_vec.reshape(-1))
        else:
            scores_path.append(_fb_sum(val_loss, is_torch, axis=0, keepdims=True).reshape(-1) / n_val_vec.reshape(-1))
        iters_path.append(last_iter)

    scores = _fb_stack(scores_path, is_torch)
    n_iter = _fb_stack(iters_path, is_torch)
    return {
        "scores": np.asarray(_to_numpy(scores), dtype=np.float64),
        "n_iter": np.asarray(_to_numpy(n_iter), dtype=np.int64),
    }


def _scalar_to_float(x):
    return float(_to_numpy(x))


def _logistic_sparse_cv_path(
    X_train,
    y_train,
    alpha_sorted,
    penalty_name,
    l1_ratio,
    max_iter,
    tol,
    device,
    X_val=None,
    y_val=None,
    sample_weight=None,
    val_sample_weight=None,
    return_path=True,
):
    """Fit a logistic sparse alpha path and optionally score validation loss.

    This CV-only path uses a fixed global Lipschitz bound and sparse proximal
    updates, avoiding per-iteration Armijo/objective synchronizations.

    Parameters
    ----------
    val_sample_weight : array-like, optional
        Per-sample weights for validation scoring. When provided, validation
        loss is computed as weighted mean.
    """
    if not _is_uniform_weight(sample_weight):
        warnings.warn(
            "_logistic_sparse_cv_path: non-uniform sample_weight not supported, "
            "falling back to general CV path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    backend = _backend_name_for_cv_device(device)
    Xb = _to_backend_float64(X_train, backend)
    yb = _to_backend_float64(y_train, backend).reshape(-1)
    alphas = np.asarray(alpha_sorted, dtype=np.float64).ravel()
    n_samples, n_features = Xb.shape

    from statgpu.backends._utils import _get_xp, xp_ones
    xp = _get_xp(backend)
    ones = xp_ones((n_samples, 1), dtype=Xb.dtype, xp=xp, ref_arr=Xb)
    X_aug = xp.concatenate([Xb, ones], axis=1)
    y_mean = _to_float_scalar(xp.mean(yb))
    coef = _zeros(n_features, backend, ref_tensor=Xb)
    _int_val = np.log(np.clip(y_mean, 1e-3, 1.0 - 1e-3) / (1.0 - np.clip(y_mean, 1e-3, 1.0 - 1e-3)))
    from statgpu.backends._array_ops import _scalar_tensor
    intercept = _scalar_tensor(_int_val, Xb)

    eig_max = _max_eigval_power(X_aug.T @ X_aug)
    L_loss = max(eig_max / (4.0 * max(int(n_samples), 1)), 1e-12)
    step = 1.0 / L_loss
    conv_interval = _CONV_INTERVAL_CV_NUMPY if backend == "numpy" else _CONV_INTERVAL_CV_FOLD
    penalty_name = str(penalty_name).lower()
    is_enet = penalty_name in ("elasticnet", "en")

    if X_val is not None and y_val is not None:
        Xv = _to_backend_float64(X_val, backend)
        yv = _to_backend_float64(y_val, backend).reshape(-1)
        swv = _to_backend_float64(val_sample_weight, backend).reshape(-1) if val_sample_weight is not None else None
    else:
        Xv = yv = swv = None

    scores = []
    score_coef_path = []
    score_intercept_path = []
    coef_path = []
    intercept_path = []
    iters = []

    for alpha in alphas:
        y_coef = _copy_arr(coef)
        y_intercept = _copy_arr(intercept) if hasattr(intercept, 'clone') else float(intercept)
        t_k = 1.0
        last_iter = 0
        for iteration in range(int(max_iter)):
            coef_old = _copy_arr(coef)
            intercept_old = _copy_arr(intercept) if hasattr(intercept, 'clone') else float(intercept)

            eta = Xb @ y_coef + y_intercept
            prob = _sigmoid(eta)
            resid = prob - yb
            grad_coef = Xb.T @ resid / n_samples
            grad_intercept = xp.mean(resid)

            w = y_coef - step * grad_coef
            if is_enet:
                thresh = float(alpha) * float(l1_ratio) * step
                denom = 1.0 + float(alpha) * (1.0 - float(l1_ratio)) * step
            else:
                thresh = float(alpha) * step
                denom = 1.0

            coef = _soft_threshold(w, thresh) / denom
            intercept = y_intercept - step * grad_intercept

            beta, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
            y_coef = coef + beta * (coef - coef_old)
            y_intercept = intercept + beta * (intercept - intercept_old)
            last_iter = iteration + 1

            if iteration < 20 or iteration % conv_interval == 0:
                delta = xp.sum(xp.abs(coef - coef_old)) + xp.abs(intercept - intercept_old)
                converged = _to_float_scalar(delta) < tol
                if converged:
                    break

        if Xv is not None:
            if backend == "torch":
                score_coef_path.append(coef.clone())
                score_intercept_path.append(intercept.clone())
            else:
                eta_v = Xv @ coef + intercept
                per_sample = -yv * eta_v + _softplus(eta_v)
                if swv is not None:
                    sw_sum = xp.sum(swv)
                    val_loss = xp.sum(swv * per_sample) / sw_sum if float(sw_sum) > 0 else xp.mean(per_sample)
                else:
                    val_loss = xp.mean(per_sample)
                score_coef_path.append(val_loss)
        if return_path:
            coef_path.append(np.asarray(_to_numpy(coef), dtype=np.float64).copy())
            intercept_path.append(_scalar_to_float(intercept))
        iters.append(last_iter)

    # Torch benefits from one alpha-path GEMM for validation.  For NumPy/CuPy
    # at these small alpha-grid widths, per-alpha GEMV is consistently steadier.
    if score_coef_path and Xv is not None:
        if backend == "torch":
            import torch
            coef_mat = torch.stack(score_coef_path, dim=1)
            intercept_vec = torch.stack(score_intercept_path).reshape(1, -1)
            eta_v = Xv @ coef_mat + intercept_vec
            per_sample = -yv.reshape(-1, 1) * eta_v + _softplus(eta_v)
            if swv is not None:
                sw_sum = swv.sum()
                if sw_sum > 0:
                    scores_tensor = (swv.reshape(-1, 1) * per_sample).sum(dim=0) / sw_sum
                else:
                    scores_tensor = per_sample.mean(dim=0)
            else:
                scores_tensor = per_sample.mean(dim=0)
            scores = _to_numpy(scores_tensor).tolist()
        else:
            # cupy/numpy path accumulates Python floats (scalar val_loss)
            scores = [float(s) for s in score_coef_path]

    out = {
        "scores": np.asarray(scores, dtype=np.float64) if scores else None,
        "n_iter": np.asarray(iters, dtype=np.int64),
    }
    if return_path:
        out["coef"] = np.vstack(coef_path).astype(np.float64, copy=False)
        out["intercept"] = np.asarray(intercept_path, dtype=np.float64)
    return out


# (Old per-loss fold-batched functions removed — replaced by _glm_sparse_cv_folds)


def _squared_error_sparse_cv_path(
    X_train,
    y_train,
    alpha_sorted,
    penalty_name,
    l1_ratio,
    max_iter,
    tol,
    device,
    X_val=None,
    y_val=None,
    sample_weight=None,
    val_sample_weight=None,
    return_path=True,
):
    """Fit a squared-error sparse alpha path with centered data.

    This is used by CV for l1/elasticnet penalties. It solves all alphas in one
    fold using a single Gram matrix and warm-started FISTA path.
    """
    if not _is_uniform_weight(sample_weight):
        warnings.warn(
            "_squared_error_sparse_cv_path: non-uniform sample_weight not supported, "
            "falling back to general CV path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    backend = _backend_name_for_cv_device(device)
    Xb = _to_backend_float64(X_train, backend)
    yb = _to_backend_float64(y_train, backend).reshape(-1)
    alphas = np.asarray(alpha_sorted, dtype=np.float64).ravel()
    n_samples, n_features = Xb.shape
    penalty_name = str(penalty_name).lower()
    is_enet = penalty_name in ("elasticnet", "en")

    from statgpu.backends._utils import _get_xp
    xp = _get_xp(backend)
    X_mean = xp.mean(Xb, axis=0)
    y_mean = xp.mean(yb)
    Xc = Xb - X_mean
    yc = yb - y_mean
    XtX = Xc.T @ Xc
    Xty = Xc.T @ yc
    coef = _zeros(n_features, backend, ref_tensor=Xb)

    eig_max = _max_eigval_power(XtX)
    L = max(eig_max / max(int(n_samples), 1), 1e-12)
    step = 1.0 / L
    conv_interval = _CONV_INTERVAL_CV_NUMPY if backend == "numpy" else _CONV_INTERVAL_CV_PATH

    if X_val is not None and y_val is not None:
        Xv = _to_backend_float64(X_val, backend)
        yv = _to_backend_float64(y_val, backend).reshape(-1)
        Xv_centered = Xv - X_mean
        swv = _to_backend_float64(val_sample_weight, backend).reshape(-1) if val_sample_weight is not None else None
    else:
        Xv = yv = Xv_centered = swv = None

    if backend in ("torch", "cupy") and not return_path and Xv_centered is not None:
        n_alpha = int(alphas.size)
        from statgpu.backends._utils import xp_asarray
        alpha_vec = xp_asarray(alphas, dtype=Xb.dtype, xp=xp, ref_arr=Xb).reshape(1, -1)
        coef_mat = _xp_zeros((n_features, n_alpha), Xb.dtype, Xb)
        y_mat = _copy_arr(coef_mat)

        t_k = 1.0
        last_iter = 0
        x_ty = Xty.reshape(-1, 1)
        for iteration in range(int(max_iter)):
            coef_old = _copy_arr(coef_mat)
            grad = (XtX @ y_mat - x_ty) / n_samples
            w = y_mat - step * grad
            if is_enet:
                thresh = alpha_vec * float(l1_ratio) * step
                denom = 1.0 + alpha_vec * (1.0 - float(l1_ratio)) * step
            else:
                thresh = alpha_vec * step
                denom = 1.0

            coef_mat = _soft_threshold(w, thresh) / denom

            beta, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
            y_mat = coef_mat + beta * (coef_mat - coef_old)
            last_iter = iteration + 1

            if iteration < 20 or iteration % conv_interval == 0:
                delta = xp.sum(xp.abs(coef_mat - coef_old), axis=0)
                if _to_float_scalar(xp.all(delta < tol)):
                    break

        pred = Xv_centered @ coef_mat + y_mean
        sq_err = (yv.reshape(-1, 1) - pred) ** 2
        if swv is not None:
            sw_col = swv.reshape(-1, 1)
            if backend == "torch":
                scores_dev = (sw_col * sq_err).sum(dim=0) / swv.sum()
            else:
                scores_dev = (sw_col * sq_err).sum(axis=0) / swv.sum()
        else:
            if backend == "torch":
                scores_dev = sq_err.mean(dim=0)
            else:
                scores_dev = sq_err.mean(axis=0)
        return {
            "scores": np.asarray(_to_numpy(scores_dev), dtype=np.float64),
            "n_iter": np.full(n_alpha, int(last_iter), dtype=np.int64),
        }

    scores = []
    scores_dev = []  # accumulate on device, sync once at end
    coef_path = []
    intercept_path = []
    iters = []

    for alpha in alphas:
        y_k = _copy_arr(coef)
        t_k = 1.0
        last_iter = 0
        for iteration in range(int(max_iter)):
            coef_old = _copy_arr(coef)
            grad = (XtX @ y_k - Xty) / n_samples
            w = y_k - step * grad
            if is_enet:
                thresh = float(alpha) * float(l1_ratio) * step
                denom = 1.0 + float(alpha) * (1.0 - float(l1_ratio)) * step
            else:
                thresh = float(alpha) * step
                denom = 1.0

            coef = _soft_threshold(w, thresh) / denom

            beta, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
            y_k = coef + beta * (coef - coef_old)
            last_iter = iteration + 1

            if backend == "numpy" or int(n_features) <= 128:
                check_convergence = iteration < 20 or iteration % conv_interval == 0
            else:
                check_convergence = iteration % conv_interval == 0
            if check_convergence:
                delta = xp.sum(xp.abs(coef - coef_old))
                if _to_float_scalar(delta) < tol:
                    break

        intercept = y_mean - X_mean @ coef
        if Xv_centered is not None:
            pred = Xv_centered @ coef + y_mean
            sq_err = (yv - pred) ** 2
            if swv is not None:
                mse = xp.sum(swv * sq_err) / xp.sum(swv)
            else:
                mse = xp.mean(sq_err)
            scores_dev.append(mse)  # keep on device
        if return_path:
            coef_path.append(np.asarray(_to_numpy(coef), dtype=np.float64).copy())
            intercept_path.append(_scalar_to_float(intercept))
        iters.append(last_iter)

    # Batch sync validation scores from device.
    if scores_dev:
        if backend == "torch":
            import torch
            scores_tensor = torch.stack(scores_dev)
            scores = _to_numpy(scores_tensor).tolist()
        elif backend == "cupy":
            import cupy as cp
            scores_arr = cp.stack(scores_dev)
            scores = _to_numpy(scores_arr).tolist()
        else:
            scores = [float(s) for s in scores_dev]

    out = {
        "scores": np.asarray(scores, dtype=np.float64) if scores else None,
        "n_iter": np.asarray(iters, dtype=np.int64),
    }
    if return_path:
        out["coef"] = np.vstack(coef_path).astype(np.float64, copy=False)
        out["intercept"] = np.asarray(intercept_path, dtype=np.float64)
    return out


# Intercept clipping bound: exp(15) ≈ 3.3M, prevents overflow in link
# functions while allowing a wide range of intercept values.
from statgpu.cross_validation._base import INTERCEPT_CLIP_BOUND as _INTERCEPT_CLIP_BOUND


class _FeatureOnlySparsePenalty:
    """Wrap a sparse penalty so the final intercept coefficient is unpenalized."""

    def __init__(self, base_penalty, n_features, backend):
        self.base_penalty = base_penalty
        self.n_features = int(n_features)
        self.backend = backend

    @property
    def name(self):
        return getattr(self.base_penalty, "name", "")

    @property
    def alpha(self):
        return float(getattr(self.base_penalty, "alpha", 0.0))

    @property
    def l1_ratio(self):
        return float(getattr(self.base_penalty, "l1_ratio", 1.0))

    def value(self, coef):
        return self.base_penalty.value(coef[: self.n_features])

    def proximal(self, w, step, backend=None):
        from statgpu.backends._array_ops import _xp, _clip, _xp_zeros
        backend = backend or self.backend
        xp = _xp(w)
        w_feat = w[: self.n_features]
        result_feat = self.base_penalty.proximal(w_feat, step, backend=backend)
        result = _xp_zeros(w.shape, w.dtype, w)
        result[: self.n_features] = result_feat
        result[self.n_features] = _clip(w[self.n_features], -_INTERCEPT_CLIP_BOUND, _INTERCEPT_CLIP_BOUND)
        return result


def _glm_sparse_cv_path(
    loss_name,
    X_train,
    y_train,
    alpha_sorted,
    penalty_name,
    l1_ratio,
    max_iter,
    tol,
    device,
    X_val=None,
    y_val=None,
    sample_weight=None,
    val_sample_weight=None,
    return_path=False,
    solver_name="fista",
    cv_mode=True,
    loss_kwargs=None,
):
    """Warm-started sparse GLM alpha path for CV.

    The helper is intentionally private: it reuses the production loss,
    penalty, and FISTA solver while avoiding estimator reconstruction and
    repeated host/device conversions inside a fold.

    When ``val_sample_weight`` is provided, validation loss is computed as
    a weighted mean instead of a simple mean.
    """
    loss_name = str(loss_name).lower()
    penalty_name = str(penalty_name).lower()
    # Allow any loss registered in the formula registry
    if loss_name not in _LOSS_RESIDUAL_FNS:
        return None
    if penalty_name not in ("l1", "elasticnet", "en"):
        return None
    if not _is_uniform_weight(sample_weight):
        warnings.warn(
            "_glm_sparse_cv_path: non-uniform sample_weight not supported, "
            "falling back to general CV path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    from statgpu.solvers import fista_solver, fista_bb_solver
    from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name
    from statgpu.penalties import get_penalty

    backend = _backend_name_for_cv_device(device)
    from statgpu.backends._utils import _get_xp
    xp = _get_xp(backend)
    Xb = _to_backend_float64(X_train, backend)
    yb = _to_backend_float64(y_train, backend).reshape(-1)
    alphas = np.asarray(alpha_sorted, dtype=np.float64).ravel()
    n_samples, n_features = Xb.shape

    from statgpu.backends._utils import xp_ones as _xp_ones_fn
    _ones = _xp_ones_fn((n_samples, 1), dtype=Xb.dtype, xp=xp, ref_arr=Xb)
    X_work = xp.concatenate([Xb, _ones], axis=1)

    if X_val is not None and y_val is not None:
        Xv = _to_backend_float64(X_val, backend)
        yv = _to_backend_float64(y_val, backend).reshape(-1)
        n_val = Xv.shape[0]
        _ones_v = _xp_ones_fn((n_val, 1), dtype=Xv.dtype, xp=xp, ref_arr=Xv)
        X_val_work = xp.concatenate([Xv, _ones_v], axis=1)
    else:
        X_val_work = yv = swv = None

    if X_val is not None and y_val is not None and val_sample_weight is not None:
        swv = _to_backend_float64(val_sample_weight, backend).reshape(-1)
    else:
        swv = None

    sw_fit = (
        _to_backend_float64(sample_weight, backend)
        if sample_weight is not None
        else None
    )
    loss_fn = _resolve_loss_name(loss_name, loss_kwargs=loss_kwargs)
    if penalty_name in ("elasticnet", "en"):
        base_penalty = get_penalty("elasticnet", alpha=float(alphas[0]), l1_ratio=float(l1_ratio))
    else:
        base_penalty = get_penalty("l1", alpha=float(alphas[0]))
    penalty = _FeatureOnlySparsePenalty(base_penalty, n_features, backend)

    lipschitz_L = None
    if not getattr(loss_fn, "_lipschitz_at_init", False):
        try:
            zero_lip = _zeros(n_features + 1, backend, ref_tensor=X_work)
            lipschitz_L = float(_to_numpy(loss_fn.lipschitz(X_work, zero_lip, y=yb)))
            if not np.isfinite(lipschitz_L) or lipschitz_L <= 0.0:
                warnings.warn(
                    "The optional closed-form Lipschitz hint was non-finite or "
                    "non-positive; the solver will estimate its step size.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                lipschitz_L = None
        except Exception as exc:
            if not _cv_lipschitz_failure_is_recoverable(exc):
                raise
            warnings.warn(
                f"The optional closed-form Lipschitz hint was unavailable "
                f"({exc}); the solver will estimate its step size.",
                RuntimeWarning,
                stacklevel=2,
            )
            lipschitz_L = None

    scores = []
    score_params_path = []
    coef_path = []
    intercept_path = []
    iters = []
    if backend == "torch":
        import torch
        y_mean = max(float(torch.mean(yb).item()), 1e-3)
    elif backend == "cupy":
        import cupy as cp
        y_mean = max(float(cp.mean(yb)), 1e-3)
    else:
        y_mean = max(float(np.mean(yb)), 1e-3)
    # Use the correct link-function inverse for intercept initialization:
    #   logistic  -> logit link:  log(y_mean / (1 - y_mean))
    #   poisson/gamma/tweedie/nb -> log link:  log(y_mean)
    if loss_name == "logistic":
        y_mean_clipped = np.clip(y_mean, 1e-7, 1.0 - 1e-7)
        init_intercept = np.log(y_mean_clipped / (1.0 - y_mean_clipped))
    else:
        init_intercept = np.log(y_mean)
    init = _zeros(n_features + 1, backend, ref_tensor=X_work)
    init[-1] = init_intercept
    solver_name = str(solver_name).lower()
    solver_fn = fista_bb_solver if solver_name == "fista_bb" else fista_solver
    for alpha in alphas:
        base_penalty.alpha = float(alpha)
        solver_kwargs = {
            "max_iter": int(max_iter),
            "tol": tol,
            "init_coef": init,
            "sample_weight": sw_fit,
        }
        if lipschitz_L is not None:
            solver_kwargs["lipschitz_L"] = lipschitz_L
        if solver_fn is fista_solver or solver_name == "fista_bb":
            solver_kwargs["cv_mode"] = bool(cv_mode)
        params, n_iter = solver_fn(
            loss_fn,
            penalty,
            X_work,
            yb,
            **solver_kwargs,
        )
        init = params
        if X_val_work is not None:
            if backend == "torch":
                score_params_path.append(params.clone())
            elif backend == "cupy":
                score_params_path.append(params.copy())
            else:
                # NumPy path: compute validation loss
                if swv is not None:
                    # Weighted loss path
                    yv_np = np.asarray(_to_numpy(yv), dtype=np.float64).ravel()
                    sw_np = np.asarray(_to_numpy(swv), dtype=np.float64).ravel()
                    Xv_np = np.asarray(_to_numpy(Xv), dtype=np.float64) if Xv is not None else None
                    params_np = np.asarray(_to_numpy(params), dtype=np.float64).ravel()
                    val = _evaluate_loss_numpy(loss_name, loss_fn,
                                               Xv_np, yv_np,
                                               params_np[:n_features],
                                               float(params_np[n_features]),
                                               True, sample_weight=sw_np)
                else:
                    val = float(loss_fn.value(X_val_work, yv, params))
                score_params_path.append(val)
        if return_path:
            params_np = np.asarray(_to_numpy(params), dtype=np.float64).ravel()
            coef_path.append(params_np[:n_features].copy())
            intercept_path.append(float(params_np[n_features]))
        iters.append(int(n_iter))

    # GPU backends: compute per-sample validation loss via registry,
    # then aggregate across samples (weighted or unweighted).
    # The registry functions work with any shape (1D or 2D batched eta).
    if score_params_path:
        _loss_params = {}
        if loss_name == "negative_binomial":
            _loss_params["alpha"] = float(getattr(loss_fn, "alpha", _NB_ALPHA_DEFAULT))
        elif loss_name == "tweedie":
            _loss_params["power"] = float(getattr(loss_fn, "power", _TWEEDIE_POWER_DEFAULT))

        if backend in ("torch", "cupy"):
            params_mat = xp.stack(score_params_path, axis=1)
            eta = X_val_work @ params_mat  # (n_val, n_alphas)
            yy = yv.reshape(-1, 1)
            per_sample = _LOSS_VALLOSS_FNS[loss_name](eta, yy, **_loss_params)
            if swv is not None:
                sw_col = swv.reshape(-1, 1)
                sw_sum = _to_float_scalar(xp.sum(swv))
                if sw_sum > 0:
                    scores_arr = xp.sum(sw_col * per_sample, axis=0) / sw_sum
                else:
                    scores_arr = xp.mean(per_sample, axis=0)
            else:
                scores_arr = xp.mean(per_sample, axis=0)
            scores = _to_numpy(scores_arr).tolist()
        else:
            scores = [_scalar_to_float(s) for s in score_params_path]

    out = {
        "scores": np.asarray(scores, dtype=np.float64) if scores else None,
        "n_iter": np.asarray(iters, dtype=np.int64),
    }
    if return_path:
        out["coef"] = np.vstack(coef_path).astype(np.float64, copy=False)
        out["intercept"] = np.asarray(intercept_path, dtype=np.float64)
    return out


def _scad_mcp_cv_path(
    loss_name,
    X_train,
    y_train,
    alpha_sorted,
    penalty_name,
    l1_ratio,
    max_iter,
    tol,
    device,
    X_val=None,
    y_val=None,
    sample_weight=None,
    val_sample_weight=None,
    return_path=False,
    max_lla_per_step=3,
    lla_tol=1e-4,
    loss_kwargs=None,
):
    """Warm-started SCAD/MCP alpha path for CV.

    For each alpha: compute LLA weights from current coef, run FISTA with
    AdaptiveL1Penalty(weights=lla_w), warm-start from previous alpha.
    Avoids per-alpha model.fit() overhead.
    """
    loss_name = str(loss_name).lower()
    penalty_name = str(penalty_name).lower()
    if penalty_name not in ("scad", "mcp"):
        return None
    if not _is_uniform_weight(sample_weight):
        warnings.warn(
            "_scad_mcp_cv_path: non-uniform sample_weight not supported, "
            "falling back to general CV path.",
            RuntimeWarning,
            stacklevel=2,
        )
        return None

    from statgpu.solvers import fista_solver
    from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name
    from statgpu.penalties import get_penalty, SCADPenalty, MCPPenalty
    from statgpu.penalties._adaptive_l1 import AdaptiveL1Penalty

    backend = _backend_name_for_cv_device(device)
    from statgpu.backends._utils import _get_xp
    xp = _get_xp(backend)
    Xb = _to_backend_float64(X_train, backend)
    yb = _to_backend_float64(y_train, backend).reshape(-1)
    alphas = np.asarray(alpha_sorted, dtype=np.float64).ravel()
    n_samples, n_features = Xb.shape

    # Augment X with intercept column
    from statgpu.backends._utils import xp_ones as _xp_ones_fn
    _ones = _xp_ones_fn((n_samples, 1), dtype=Xb.dtype, xp=xp, ref_arr=Xb)
    X_work = xp.concatenate([Xb, _ones], axis=1)

    # Validation data
    if X_val is not None and y_val is not None:
        Xv = _to_backend_float64(X_val, backend)
        yv = _to_backend_float64(y_val, backend).reshape(-1)
        n_val = Xv.shape[0]
        if backend == "torch":
            ones_v = xp.ones((n_val, 1), dtype=Xv.dtype, device=Xv.device)
            X_val_work = xp.concatenate([Xv, ones_v], axis=1)
        elif backend == "cupy":
            ones_v = xp.ones((n_val, 1), dtype=Xv.dtype)
            X_val_work = xp.concatenate([Xv, ones_v], axis=1)
        else:
            ones_v = np.ones((n_val, 1), dtype=Xv.dtype)
            X_val_work = np.concatenate([Xv, ones_v], axis=1)
    else:
        X_val_work = yv = None

    # Validation sample weights
    if val_sample_weight is not None and X_val_work is not None:
        swv = _to_backend_float64(val_sample_weight, backend).reshape(-1)
    else:
        swv = None

    loss_fn = _resolve_loss_name(loss_name, loss_kwargs=loss_kwargs)

    # Create SCAD/MCP penalty object
    if penalty_name == "scad":
        scad_penalty = SCADPenalty(alpha=float(alphas[0]))
    else:
        scad_penalty = MCPPenalty(alpha=float(alphas[0]))

    # Precompute XtX and Lipschitz for squared_error
    _is_quadratic = (loss_name == "squared_error")
    X_mean = None
    y_mean = None
    if _is_quadratic:
        X_mean = xp.mean(X_work[:, :n_features], axis=0)
        y_mean = xp.mean(yb)
        Xc = X_work[:, :n_features] - X_mean
        yc = yb - y_mean
        XtX = Xc.T @ Xc / n_samples
        Xty = Xc.T @ yc / n_samples
        eig_max = _max_eigval_power(XtX)
        L_base = max(eig_max * 1.01, 1.0)  # small safety factor for numerical stability
    else:
        # For GLM losses, compute Lipschitz from loss
        _zero = _zeros(n_features + 1, backend, ref_tensor=Xb)
        L_base = float(_to_numpy(loss_fn.lipschitz(X_work, _zero, y=yb)))
        _safety = getattr(loss_fn, '_lipschitz_safety', 1.0)
        if _safety > 1.0:
            L_base *= _safety

    scores = []
    scores_dev = []
    coef_path = []
    intercept_path = []
    iters = []
    L_glm = None  # Lipschitz constant for GLM losses (computed once)

    # Pre-build loss-specific params (avoid dict construction in loop)
    _loss_params = {}
    if loss_name == "negative_binomial":
        _loss_params["alpha"] = float(getattr(loss_fn, "alpha", _NB_ALPHA_DEFAULT))
    elif loss_name == "tweedie":
        _loss_params["power"] = float(getattr(loss_fn, "power", _TWEEDIE_POWER_DEFAULT))

    # Initialize coef (warm-start from zeros or previous fold)
    coef = _zeros(n_features + 1, backend, ref_tensor=Xb)

    # Pre-create inner penalty object (reuse across LLA iterations)
    inner_pen = AdaptiveL1Penalty(alpha=1.0)

    for alpha in alphas:
        scad_penalty.alpha = float(alpha)

        # LLA outer loop
        for lla_iter in range(max_lla_per_step):
            # Compute LLA weights from current coef (features only, intercept gets 0)
            lla_w_feat = scad_penalty.lla_weights(coef[:n_features])
            _zero_scalar = _zeros(1, backend, ref_tensor=coef)
            lla_w = xp.concatenate([lla_w_feat, _zero_scalar])

            # Update weights in-place (avoid object creation overhead)
            inner_pen._weights = lla_w

            coef_before_lla = _copy_arr(coef)
            iteration = -1  # default if max_iter=0

            # FISTA inner solve with warm-start
            # Cap iterations for CV to keep SCAD/MCP paths fast
            _inner_max_iter = min(int(max_iter), _FISTA_MAX_ITER_CV)
            if _is_quadratic:
                # Squared error: use precomputed XtX
                step = 1.0 / L_base
                y_k = _copy_arr(coef)
                t_k = 1.0
                for iteration in range(_inner_max_iter):
                    coef_old = _copy_arr(coef)
                    grad = XtX @ y_k[:n_features] - Xty
                    grad_full = xp.concatenate([grad, _zeros(1, backend, ref_tensor=grad)])

                    w = y_k - step * grad_full
                    coef = inner_pen.proximal(w, step, backend=backend)

                    beta_mom, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
                    y_k = coef + beta_mom * (coef - coef_old)

                    # Convergence check (device-side, every 10 iters for CV)
                    if iteration % 10 == 0 and iteration > 0:
                        delta = _abs_sum_dev(coef - coef_old)
                        if _device_gt(tol, delta):
                            break
            else:
                # GLM loss: direct FISTA loop with device-side convergence.
                # Precompute Lipschitz constant once (reuse across alphas).
                if L_glm is None:
                    _zero = _zeros(n_features + 1, backend, ref_tensor=Xb)
                    L_glm = float(_to_numpy(loss_fn.lipschitz(X_work, _zero, y=yb)))
                    _safety = getattr(loss_fn, '_lipschitz_safety', 1.0)
                    if _safety > 1.0:
                        L_glm *= _safety
                    # Y-scaling for exp-link families
                    _loss_name_inner = getattr(loss_fn, 'name', '')
                    _skip_ys = getattr(loss_fn, '_lipschitz_uses_y', False)
                    if _loss_name_inner not in ('squared_error',) and not _skip_ys:
                        _y_abs = np.abs(_to_numpy(yb))
                        _y_mean = float(np.mean(_y_abs))
                        _y_max = float(np.max(_y_abs))
                        _y_scale = min(10.0, max(1.0, np.sqrt(_y_mean * _y_max)))
                        if _y_scale > 1.0:
                            L_glm *= _y_scale
                    L_glm = max(L_glm, 1.0)

                step = 1.0 / L_glm
                y_k = _copy_arr(coef)
                t_k = 1.0
                for iteration in range(_inner_max_iter):
                    coef_old = _copy_arr(coef)

                    # Gradient: loss.gradient(X, y, coef)
                    grad = loss_fn.gradient(X_work, yb, y_k)

                    # Proximal step
                    w = y_k - step * grad
                    coef = inner_pen.proximal(w, step, backend=backend)

                    # Momentum
                    beta_mom, t_k = _nesterov_momentum(t_k, beta_cap=0.5)
                    y_k = coef + beta_mom * (coef - coef_old)

                    # Convergence check (device-side, every 10 iters for CV)
                    if iteration % 10 == 0 and iteration > 0:
                        delta = _abs_sum_dev(coef - coef_old)
                        if _device_gt(tol, delta):
                            break

            # LLA convergence check
            delta = _abs_sum_dev(coef - coef_before_lla)
            if _device_gt(lla_tol, delta):
                break

        # Extract coef and compute intercept from centered-data fit.
        # For squared_error, the FISTA loop works on centered X/y, so
        # coef[n_features] stays at zero. Compute the correct intercept.
        if backend == "torch":
            coef_feat = coef[:n_features]
            coef_np = coef_feat.detach().cpu().numpy()
        elif backend == "cupy":
            coef_feat = coef[:n_features]
            coef_np = coef_feat.get()
        else:
            coef_feat = coef[:n_features]
            coef_np = coef_feat.copy()

        if _is_quadratic and X_mean is not None:
            # intercept = y_mean - X_mean @ coef_features (from centering)
            intercept = float(y_mean - float(_to_numpy(xp.dot(X_mean, coef_feat))))
            # Update coef[n_features] so validation uses correct intercept
            coef[n_features] = intercept
        else:
            if backend == "torch":
                intercept = float(coef[n_features].item())
            elif backend == "cupy":
                intercept = float(coef[n_features].get())
            else:
                intercept = float(coef[n_features])

        # Validation loss on device (weighted if val_sample_weight provided)
        if X_val_work is not None:
            if swv is not None:
                # Per-sample weighted loss
                eta_v = X_val_work @ coef
                if loss_name == "squared_error":
                    per_sample = (yv - eta_v) ** 2
                else:
                    per_sample = _LOSS_VALLOSS_FNS[loss_name](eta_v, yv, **_loss_params)
                sw_sum = _to_float_scalar(xp.sum(swv))
                val_loss = _to_float_scalar(xp.sum(swv * per_sample)) / max(sw_sum, 1e-15)
            else:
                val_loss = loss_fn.value(X_val_work, yv, coef)
            # Normalize to Python float to avoid mixing types in scores_dev
            scores_dev.append(float(val_loss) if not isinstance(val_loss, float) else val_loss)

        if return_path:
            coef_path.append(coef_np)
            intercept_path.append(intercept)
        iters.append(iteration + 1)

    # Batch sync validation scores (all values are Python floats)
    if scores_dev:
        scores = [float(s) for s in scores_dev]

    out = {
        "scores": np.asarray(scores, dtype=np.float64) if scores else None,
        "n_iter": np.asarray(iters, dtype=np.int64),
    }
    if return_path:
        out["coef"] = np.vstack(coef_path).astype(np.float64, copy=False)
        out["intercept"] = np.asarray(intercept_path, dtype=np.float64)
    return out


# ---------------------------------------------------------------------------
# Data-driven GPU device selection thresholds for CV
# ---------------------------------------------------------------------------
# Each entry: (loss, penalties, min_nx, min_features, reason, or_min_features)
# - loss: loss name or None (matches any non-squared-error)
# - penalties: tuple of penalty names that trigger GPU evaluation
# - min_nx: minimum n_samples * n_features to consider GPU
# - min_features: minimum n_features (0 = no feature threshold)
# - reason: explanation string for the auto-selection decision
# - or_min_features: if >0, also allow GPU when n_features >= or_min_features
#                    AND n_samples*n_features >= 1_000_000 (OR with primary cond)
# If the condition is met and torch.cuda is available → "torch", else → "cpu".
_CV_DEVICE_THRESHOLDS = [
    ("squared_error", ("l1", "elasticnet", "en"), 1_000_000, 256,
     "medium squared-error sparse CV benefits from batched torch alpha path", 0),
    (None, ("scad", "mcp"), 1_000_000, 0,
     "large GLM SCAD/MCP CV benefits from torch async FISTA", 0),
    ("logistic", ("l1", "elasticnet", "en"), 1_000_000, 500,
     "high-dimensional logistic sparse CV benefits from torch", 0),
    ("logistic", ("l1", "elasticnet", "en"), 500_000, 100,
     "medium logistic sparse CV benefits from fold-batched torch path", 0),
    ("poisson", ("l1", "elasticnet", "en"), 1_000_000, 500,
     "high-dimensional poisson sparse CV benefits from torch", 0),
    ("gamma", ("l1", "elasticnet", "en"), 2_000_000, 500,
     "large high-dimensional gamma sparse CV benefits from torch", 0),
    ("inverse_gaussian", ("l1", "elasticnet", "en"), 2_000_000, 500,
     "large high-dimensional inverse-gaussian sparse CV benefits from torch", 0),
    ("tweedie", ("l1", "elasticnet", "en"), 300_000, 0,
     "medium tweedie sparse CV is faster on torch", 0),
]
# Special: always-CPU losses (regardless of problem size)
_CV_DEVICE_ALWAYS_CPU = {
    "negative_binomial": "negative-binomial CV is faster on CPU for current benchmarked sizes",
}


class PenalizedGLM_CV(CVEstimatorBase):
    """Cross-validated penalized GLM and right-censored Cox estimator.

    Scalar-response losses use the optimized GLM CV engine and fit an intercept;
    no public fit_intercept parameter is exposed here. loss="cox_ph" instead
    uses a dedicated survival target and no-intercept contract.

    Parameters
    ----------
    loss : str, default='squared_error'
        Scalar-response loss; cox_ph uses a separate survival contract.
    penalty : str or Penalty, default='l2'
        Tunable supported penalty; none is rejected as non-tunable.
    alpha_grid : array-like or None, default=None
        Explicit finite grid; ordinary tunable penalties require positive values. An omitted grid is generated for the selected loss/penalty.
    n_alphas : int, default=100
        Requested automatic grid size.
    l1_ratio : float, default=0.5
        Fixed Elastic Net mixture, not a sequence searched by this class.
    cv : int, default=5
        Generated shuffled K-fold count.
    cv_splits : iterable or None, default=None
        Explicit disjoint nonempty integer train/validation indices; one-shot iterators are materialized and reused.
    random_state : int or None, default=0
        Seed for generated folds.
    device : str or Device, default='auto'
        Explicit cpu/cuda/torch or size-aware automatic CV routing; inspect cv_selected_device_.
    max_iter : int, default=1000
        Strict fold/refit iteration budget.
    tol : float, default=0.0001
        Strict fold/refit tolerance.
    solver : str, default='auto'
        Requested compatible solver; inference does not choose a different tuning grid.
    cv_strategy : str, default='strict'
        strict or two_stage; two_stage screens approximately before strict refinement.
    acknowledge_approx : bool, default=False
        Acknowledge two-stage approximation and suppress its warning.
    refine_top_k : int, default=3
        Number of promising candidates to refine, subject to refinement safeguards.
    loss_kwargs : dict or None, default=None
        Family/link settings forwarded to fits and validation loss.
    penalty_kwargs : dict or None, default=None
        Penalty-specific configuration.
    compute_inference : bool, default=False
        Keyword-only; supported final-refit inference, not fold inference.
    inference_method : str, default='auto'
        Keyword-only final-refit inference request.
    cov_type : str, default='nonrobust'
        Keyword-only final-refit covariance.
    hac_maxlags : int or None, default=None
        Keyword-only; retained only where the final inference method supports HAC.

    Methods
    -------
    fit(X, y, sample_weight=None)
        Return self; scalar-response shapes are (n, p) and (n,). No formula input.
    predict(X)
        Delegate to the selected full-data estimator.
    score(X, y, sample_weight=None)
        Scalar-response R-squared, including on logistic labels. Cox uses its
        concordance score. Neither is the negative validation loss best_score_.
    summary(*args, **kwargs)
        Currently raises AttributeError after successful generic final-refit
        inference because the final estimator has no summary method. Read
        estimator_._inference_result.to_dict(), or to_dataframe() with pandas.
    get_params(deep=True), set_params(**params)
        Shared configuration; get_params materializes one-shot custom folds.
    adjust_pvalues, combine_pvalues, bootstrap_statistic, permutation_test
        Shared statistical helpers.

    Attributes
    ----------
    alpha_ : float
        Selected alpha, minimizing mean held-out loss.
    alpha_grid_ : numpy.ndarray of shape (a,)
        Actual alpha grid.
    best_score_ : float
        Negative selected mean validation loss, not final-estimator R-squared.
    cv_results_ : dict
        alpha (a,), mean_score (a,), all_scores (f, a), device_sizing_fold_count,
        cv_strategy_, cv_selected_device_, mean_score_stage1, all_scores_stage1,
        refined_mask (a,). Score arrays contain losses; smaller is better.
        Stage-one arrays are None in strict mode.
    estimator_, coef_, intercept_ : fitted state
        Selected full-data estimator, NumPy slopes (p,), scalar intercept.
    cv_strategy_, cv_selected_device_ : str
        Executed strategy and chosen CV device.

    Notes
    -----
    Inference runs on the final full-data refit only and conditions on selected
    alpha; it does not correct tuning uncertainty. Custom cv_splits can be a
    reusable sequence or one-shot iterator, materialized privately for reuse
    across fits, cloning and serialization without rewriting the public input.
    """

    def __init__(
        self,
        loss: str = 'squared_error',
        penalty: str = 'l2',
        alpha_grid=None,
        n_alphas: int = 100,
        l1_ratio: float = 0.5,
        cv: int = 5,
        cv_splits=None,
        random_state: Optional[int] = 0,
        device: Union[str, Device] = Device.AUTO,
        max_iter: int = 1000,
        tol: float = 1e-4,
        solver: str = 'auto',
        cv_strategy: str = "strict",
        acknowledge_approx: bool = False,
        refine_top_k: int = 3,
        loss_kwargs: Optional[dict] = None,
        penalty_kwargs: Optional[dict] = None,
    ):
        super().__init__(cv=cv, random_state=random_state, device=device)
        self.cv_splits = cv_splits
        self._cv_split_source = None
        self._cv_split_snapshot = None
        cv_strategy = str(cv_strategy).lower()
        if cv_strategy not in ("strict", "two_stage"):
            raise ValueError(
                "cv_strategy must be either 'strict' or 'two_stage', "
                f"got {cv_strategy!r}."
            )
        if int(refine_top_k) < 1:
            raise ValueError("refine_top_k must be a positive integer")
        self.loss = loss
        self._loss_kwargs = loss_kwargs or {}
        self._penalty_kwargs = penalty_kwargs or {}
        self.penalty = penalty
        self._alpha_grid_input = alpha_grid
        self.n_alphas = n_alphas
        self.l1_ratio = l1_ratio
        self.max_iter = max_iter
        self.tol = tol
        self.solver = solver
        self.cv_strategy = cv_strategy
        self.acknowledge_approx = bool(acknowledge_approx)
        self.refine_top_k = int(refine_top_k)

        self.alpha_ = None
        self.alpha_grid_ = None
        self.cv_strategy_ = None
        self.cv_selected_device_ = None
        self._cv_auto_reason_ = None

    @staticmethod
    def _is_one_shot_cv_splits(value):
        if value is None:
            return False
        try:
            return iter(value) is value
        except TypeError:
            return False

    def _materialize_cv_splits(self):
        """Materialize a one-shot custom splitter once without rewriting it."""
        splits = self.cv_splits
        if splits is None or not self._is_one_shot_cv_splits(splits):
            return splits
        if self._cv_split_source is splits and self._cv_split_snapshot is not None:
            return self._cv_split_snapshot
        snapshot = list(splits)
        self._cv_split_source = splits
        self._cv_split_snapshot = snapshot
        return snapshot

    def get_params(self, deep=True):
        """Expose reusable custom folds for cloning without changing public state."""
        params = super().get_params(deep=deep)
        if self._is_one_shot_cv_splits(params.get("cv_splits")):
            params["cv_splits"] = self._materialize_cv_splits()
        return params

    def __getstate__(self):
        """Serialize one-shot custom folds as a reusable constructor sequence."""
        import copy

        state = self.__dict__.copy()
        raw_params = state.get("_constructor_params_raw")
        public_one_shot = self._is_one_shot_cv_splits(state.get("cv_splits"))
        raw_one_shot = (
            isinstance(raw_params, dict)
            and self._is_one_shot_cv_splits(raw_params.get("cv_splits"))
        )
        if public_one_shot or raw_one_shot:
            reusable = copy.deepcopy(self._materialize_cv_splits())
            state["cv_splits"] = reusable
            if isinstance(raw_params, dict):
                raw_params = raw_params.copy()
                raw_params["cv_splits"] = copy.deepcopy(reusable)
                state["_constructor_params_raw"] = raw_params

        state["_cv_split_source"] = None
        state["_cv_split_snapshot"] = None
        return state

    def _reset_cv_fit_state(self):
        """Clear fitted selection state before every CV invocation."""
        self._fitted = False
        self.alpha_ = None
        self.alpha_grid_ = None
        self.best_score_ = None
        self.cv_results_ = None
        self.estimator_ = None
        self.coef_ = None
        self.intercept_ = None
        self.cv_strategy_ = None
        self.cv_selected_device_ = None
        self._cv_auto_reason_ = None

    def _solver_for_cv(self, cv_device=None, X=None):
        """Return the strict internal solver used by the CV loop."""
        solver = str(self._solver).lower()
        if solver != "auto":
            return solver
        from statgpu.linear_model.penalized._fit_mixin import _preferred_penalized_glm_solver

        return _preferred_penalized_glm_solver(
            self.loss,
            getattr(self.penalty, "name", self.penalty),
            backend_name=_backend_name_for_cv_device(
                self._device if cv_device is None else cv_device
            ),
            l1_ratio=self.l1_ratio,
            cv_mode=True,
            problem_size=None if X is None else int(X.shape[0]) * int(X.shape[1]),
        )

    def _effective_cv_device(self, X, penalty_name, n_alphas, *, n_folds=None):
        """Resolve device for CV-level work; explicit devices are untouched."""
        self.cv_selected_device_ = self._device
        self._cv_auto_reason_ = None
        if _device_to_name(self._device) != "auto":
            return self._device

        n_samples, n_features = X.shape
        penalty_name = str(penalty_name).lower()
        loss_name = str(self.loss).lower()
        nx = int(n_samples) * int(n_features)
        fold_count = int(self._cv) if n_folds is None else int(n_folds)
        if fold_count < 1:
            raise ValueError("n_folds must be a positive integer")

        # Small problems: always CPU
        if nx < _SMALL_PROBLEM_THRESHOLD:
            self.cv_selected_device_ = "cpu"
            self._cv_auto_reason_ = "small CV problem is faster on CPU"
            return "cpu"

        # Always-CPU losses
        if loss_name in _CV_DEVICE_ALWAYS_CPU and penalty_name in ("l2", "l1", "elasticnet", "en"):
            self.cv_selected_device_ = "cpu"
            self._cv_auto_reason_ = _CV_DEVICE_ALWAYS_CPU[loss_name]
            return "cpu"

        # Data-driven threshold lookup
        for rule_loss, rule_penalties, min_nx, min_features, reason, or_min_feat in _CV_DEVICE_THRESHOLDS:
            loss_match = (rule_loss is None and loss_name != "squared_error") or rule_loss == loss_name
            if loss_match and penalty_name in rule_penalties:
                # Primary condition: nx >= min_nx AND n_features >= min_features
                cond = nx >= min_nx and int(n_features) >= min_features
                # OR condition: n_features >= or_min_feat AND nx >= 1_000_000
                if not cond and or_min_feat > 0:
                    cond = int(n_features) >= or_min_feat and nx >= 1_000_000
                if cond and _cuda_backend_available("torch"):
                    self.cv_selected_device_ = "torch"
                    self._cv_auto_reason_ = reason
                    return "torch"
                self.cv_selected_device_ = "cpu"
                self._cv_auto_reason_ = reason.replace("benefits from", "is faster on CPU below break-even for")
                return "cpu"

        # Fallback: large effective work → GPU
        continuation_factor = 20 if loss_name != "squared_error" and penalty_name in ("scad", "mcp") else 1
        effective_work = nx * fold_count * int(n_alphas) * continuation_factor
        if effective_work < _GPU_BREAK_EVEN_THRESHOLD:
            self.cv_selected_device_ = "cpu"
            self._cv_auto_reason_ = "CV effective work is below GPU break-even"
            return "cpu"

        # Resolve an operational backend rather than treating an importable GPU
        # wheel as evidence that its CUDA driver and device are usable.
        if _cuda_backend_available("torch"):
            self.cv_selected_device_ = "torch"
            self._cv_auto_reason_ = "GPU selected for large CV effective work"
            return "torch"
        if _cuda_backend_available("cupy"):
            self.cv_selected_device_ = "cuda"
            self._cv_auto_reason_ = "GPU selected for large CV effective work"
            return "cuda"
        self.cv_selected_device_ = "cpu"
        self._cv_auto_reason_ = "No GPU available, falling back to CPU"
        return "cpu"

    def _generate_alpha_grid(self, X, y, sample_weight=None):
        """Auto-generate an alpha grid on the fitted average-loss scale."""
        from statgpu.linear_model.penalized._base import PenalizedGeneralizedLinearModel

        X_np = _to_numpy(X).astype(np.float64)
        y_np = _to_numpy(y).astype(np.float64).ravel()
        n = X_np.shape[0]
        if sample_weight is None:
            sw_np = None
            normalization = float(n)
        else:
            sw_np = np.asarray(_to_numpy(sample_weight), dtype=np.float64).reshape(-1)
            if sw_np.shape[0] != n:
                raise ValueError("sample_weight must have length n_samples")
            if not np.all(np.isfinite(sw_np)):
                raise ValueError("sample_weight must be finite")
            if np.any(sw_np < 0):
                raise ValueError("sample_weight must be non-negative")
            normalization = float(np.sum(sw_np))
            if normalization <= 0.0:
                raise ValueError("sample_weight must have a positive sum")

        loss_name = str(self.loss).lower().strip()
        if loss_name == 'squared_error':
            if sw_np is None:
                x_mean = np.mean(X_np, axis=0)
                y_mean = float(np.mean(y_np))
                grad = (X_np - x_mean).T @ (y_np - y_mean) / normalization
            else:
                x_mean = np.sum(X_np * sw_np[:, None], axis=0) / normalization
                y_mean = float(np.sum(y_np * sw_np) / normalization)
                grad = (X_np - x_mean).T @ (sw_np * (y_np - y_mean)) / normalization
            alpha_max = float(np.max(np.abs(grad)))
        elif loss_name == 'logistic':
            if sw_np is None:
                mu_null = float(np.mean(y_np))
                grad = X_np.T @ (y_np - mu_null) / normalization
            else:
                mu_null = float(np.sum(y_np * sw_np) / normalization)
                grad = X_np.T @ (sw_np * (y_np - mu_null)) / normalization
            alpha_max = float(np.max(np.abs(grad)))
        elif loss_name == "quantile":
            from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name

            loss_fn = _resolve_loss_name(
                "quantile",
                loss_kwargs=getattr(self, "_loss_kwargs", None),
            )
            tau = float(getattr(loss_fn, "_tau", getattr(loss_fn, "quantile", 0.5)))
            score = _quantile_zero_score(
                X_np,
                y_np,
                tau,
                sample_weight=sw_np,
            )
            alpha_max = _penalty_alpha_max_from_score(
                score,
                self.penalty,
                getattr(self, "_penalty_kwargs", None),
            )
        else:
            try:
                model = PenalizedGeneralizedLinearModel(
                    loss=self.loss, penalty='l2', alpha=0.0,
                    device='cpu', compute_inference=False, max_iter=5,
                    loss_kwargs=getattr(self, '_loss_kwargs', None),
                    penalty_kwargs=getattr(self, '_penalty_kwargs', None),
                )
                model.fit(X_np, y_np, sample_weight=sw_np)
                residual = y_np - _to_numpy(model.predict(X_np))
                if sw_np is None:
                    grad = X_np.T @ residual / normalization
                else:
                    grad = X_np.T @ (sw_np * residual) / normalization
                alpha_max = float(np.max(np.abs(grad)))
            except Exception as e:
                if not _cv_alpha_grid_failure_is_recoverable(e):
                    raise
                warnings.warn(
                    f"Alpha grid estimation failed ({e}), using alpha_max=1.0",
                    RuntimeWarning,
                    stacklevel=2,
                )
                alpha_max = 1.0

        # For ElasticNet, the L1 component threshold is alpha*l1_ratio,
        # so alpha_max must use the effective penalty object's mixing weight.
        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        if penalty_name in ("elasticnet", "en"):
            _l1r = float(getattr(self.penalty, "l1_ratio", self.l1_ratio))
            if _l1r > 0.0:
                alpha_max = alpha_max / _l1r

        if alpha_max <= 0:
            warnings.warn(
                f"Alpha grid estimation returned {alpha_max}, using alpha_max=1.0",
                RuntimeWarning,
                stacklevel=2,
            )
            alpha_max = 1.0

        grid = np.geomspace(alpha_max, max(alpha_max * 1e-4, 1e-12), self._n_alphas)
        return grid

    def _solve_ridge_fold_batch(self, X_train, y_train, X_val, y_val, alphas):
        """Batch solve Ridge CV for all alphas using eigendecomposition."""
        X_train_np = _to_numpy(X_train).astype(np.float64)
        y_train_np = _to_numpy(y_train).astype(np.float64).ravel()
        X_val_np = _to_numpy(X_val).astype(np.float64)
        y_val_np = _to_numpy(y_val).astype(np.float64).ravel()
        alphas_np = _to_numpy(alphas).astype(np.float64).ravel()
        return _ridge_eig_batch(X_train_np, y_train_np, X_val_np, y_val_np, alphas_np)

    def _evaluate_single(self, model, X_val, y_val, loss_fn=None, X_val_np=None, y_val_np=None, sample_weight=None):
        """Evaluate a fitted model on validation data, return validation loss.

        Parameters
        ----------
        loss_fn : optional, pre-resolved loss function (avoids repeated import)
        X_val_np, y_val_np : optional, pre-cached numpy validation data (avoids D2H)
        sample_weight : optional, per-sample weights for weighted validation loss
        """
        from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name

        if loss_fn is None:
            loss_fn = _resolve_loss_name(self.loss)
        if X_val_np is None:
            X_val_np = _to_numpy(X_val).astype(np.float64)
        if y_val_np is None:
            y_val_np = _to_numpy(y_val).astype(np.float64).ravel()
        n_val = X_val_np.shape[0]

        try:
            val_loss = _evaluate_loss_numpy(
                self.loss,
                loss_fn,
                X_val_np,
                y_val_np,
                _to_numpy(model.coef_).ravel(),
                float(model.intercept_),
                model.fit_intercept,
                sample_weight=sample_weight,
            )
        except Exception as primary_exc:
            _raise_cv_infrastructure_failure(primary_exc)
            _raise_unless_recoverable_cv_loss_failure(primary_exc)
            warnings.warn(
                f"Optimized validation scoring for '{self.loss}' was unavailable "
                "or numerically invalid; retrying the same declared objective "
                "through the generic loss interface.",
                RuntimeWarning,
                stacklevel=2,
            )
            # Preserve the declared objective by retrying through the generic
            # loss interface, including analytic validation weights.
            try:
                if model.fit_intercept:
                    X_design = np.column_stack([np.ones(n_val), X_val_np])
                    coef_full = np.concatenate(
                        [[float(model.intercept_)], _to_numpy(model.coef_).ravel()]
                    )
                else:
                    X_design = X_val_np
                    coef_full = _to_numpy(model.coef_).ravel()
                val_loss = float(
                    loss_fn.value(
                        X_design,
                        y_val_np,
                        coef_full,
                        sample_weight=(
                            None
                            if sample_weight is None
                            else np.asarray(_to_numpy(sample_weight), dtype=np.float64).ravel()
                        ),
                    )
                )
            except Exception as fallback_exc:
                _raise_cv_infrastructure_failure(fallback_exc)
                _raise_unless_recoverable_cv_loss_failure(fallback_exc)
                if not _is_squared_error_loss_name(self.loss):
                    raise RuntimeError(
                        f"Could not evaluate declared validation loss '{self.loss}'. "
                        "Refusing to substitute mean squared error because that "
                        "could select a different regularization parameter."
                    ) from fallback_exc
                y_pred_np = _to_numpy(model.predict(X_val_np)).ravel()
                val_loss = _weighted_mse_fallback(
                    y_val_np, y_pred_np, sample_weight=sample_weight
                )
                warnings.warn(
                    "_evaluate_single: both squared-error evaluators failed; "
                    "using an equivalent weighted-MSE calculation.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return val_loss

    @staticmethod
    def _populate_refit_model(model, coef, intercept, X, device, n_iter=None):
        """Set standard attributes on a refit model from path results."""
        model.coef_ = np.asarray(coef, dtype=np.float64)
        model.intercept_ = float(intercept)
        if n_iter is not None:
            model.n_iter_ = int(n_iter)
        model._params = np.concatenate([[float(intercept)], np.asarray(coef, dtype=np.float64)])
        model._nobs = int(X.shape[0])
        n_params = int(X.shape[1]) + (1 if bool(getattr(model, 'fit_intercept', True)) else 0)
        model._df_resid = int(X.shape[0]) - n_params
        model._selected_backend_name = _backend_name_for_cv_device(device)
        model._fitted = True
        return model

    def _refit_best(self, X, y, best_alpha, sample_weight=None):
        """Refit on full data with best alpha.

        For squared_error + l2, solve the same centered Ridge objective by
        eigendecomposition on the resolved backend, including analytic weights.
        """
        from statgpu.linear_model.penalized._base import PenalizedGeneralizedLinearModel

        # Resolve refit device (used by Ridge and general paths)
        refit_device = self._device
        if _device_to_name(self._device) == "auto":
            refit_device = getattr(self, "cv_selected_device_", self._device) or self._device

        # Preserve the CPU eigensolve objective without sending accelerator
        # designs/responses to NumPy and merely relabelling the fitted model.
        # Weighted Ridge uses the same O(p³) native eigensolve.
        if self.loss == 'squared_error' and self.penalty == 'l2':
            model = PenalizedGeneralizedLinearModel(
                loss='squared_error', penalty='l2', alpha=best_alpha,
                device=refit_device, compute_inference=False,
                max_iter=self._max_iter, tol=self._tol,
                loss_kwargs=getattr(self, '_loss_kwargs', None),
            )
            backend = model._get_backend()
            coef, intercept = _ridge_eig_single_backend(
                X, y, best_alpha, backend, sample_weight=sample_weight,
            )
            return self._populate_refit_model(
                model, _to_numpy(coef), _to_float_scalar(intercept), X, refit_device,
            )

        can_infer = (self.loss == 'squared_error' and self.penalty == 'l2')
        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        from statgpu.penalties import Penalty
        refit_penalty = (
            copy.deepcopy(self.penalty)
            if isinstance(self.penalty, Penalty)
            else self.penalty
        )
        if isinstance(refit_penalty, Penalty) and hasattr(refit_penalty, "alpha"):
            refit_penalty.alpha = float(best_alpha)
        alpha_arr = np.asarray([best_alpha], dtype=np.float64)

        # Try specialized refit paths (each returns model or None)
        refit_paths = []
        if self.loss == "logistic" and penalty_name in ("l1", "elasticnet", "en"):
            refit_paths.append(lambda: _logistic_sparse_cv_path(
                X, y, alpha_arr, penalty_name, self.l1_ratio,
                _logistic_sparse_effective_max_iter(self._max_iter, refit_device, penalty_name, refit=True),
                self._tol, refit_device, sample_weight=sample_weight,
            ))
        if self.loss == "squared_error" and penalty_name in ("l1", "elasticnet", "en"):
            refit_paths.append(lambda: _squared_error_sparse_cv_path(
                X, y, alpha_arr, penalty_name, self.l1_ratio,
                self._max_iter, self._tol, refit_device, sample_weight=sample_weight,
            ))
        cv_solver = self._solver_for_cv(refit_device, X=X)
        if self._uses_glm_sparse_path(penalty_name, cv_solver):
            refit_paths.append(lambda: _glm_sparse_cv_path(
                self.loss, X, y, alpha_arr, penalty_name, self.l1_ratio,
                self._max_iter, self._tol, refit_device,
                return_path=True, solver_name=cv_solver, cv_mode=False,
                sample_weight=sample_weight,
            ))

        for get_path in refit_paths:
            path = get_path()
            if path is not None:
                model = PenalizedGeneralizedLinearModel(
                    loss=self.loss, penalty=refit_penalty, alpha=best_alpha,
                    l1_ratio=self.l1_ratio, device=refit_device,
                    compute_inference=False, max_iter=self._max_iter,
                    tol=self._tol, solver=cv_solver,
                    loss_kwargs=getattr(self, '_loss_kwargs', None),
                    penalty_kwargs=getattr(self, '_penalty_kwargs', None),
                )
                return self._populate_refit_model(
                    model, path["coef"][-1], path["intercept"][-1],
                    X, refit_device, n_iter=path["n_iter"][-1],
                )

        # General fallback: model.fit()
        model = PenalizedGeneralizedLinearModel(
            loss=self.loss, penalty=refit_penalty, alpha=best_alpha,
            l1_ratio=self.l1_ratio, device=refit_device,
            compute_inference=can_infer, max_iter=self._max_iter,
            tol=self._tol, solver=cv_solver,
            loss_kwargs=getattr(self, '_loss_kwargs', None),
            penalty_kwargs=getattr(self, '_penalty_kwargs', None),
        )

        # Quantile sparse CV folds on accelerator backends use the maintained
        # async/deferred-check FISTA route. Reuse that same numerical route for
        # the selected full-data refit instead of dropping back to generic
        # pinball backtracking, which can fail Armijo at a non-smooth kink.
        # The marker is call-local to this refit and is removed before the
        # fitted estimator is published; ordinary direct Quantile fits retain
        # their existing FISTA semantics.
        _quantile_async_refit = _uses_quantile_async_sparse_fista(
            self.loss,
            penalty_name,
            refit_device,
            cv_solver,
        )
        if _quantile_async_refit:
            model._quantile_cv_async_fista = True
        try:
            model.fit(X, y, sample_weight=sample_weight)
        finally:
            if hasattr(model, "_quantile_cv_async_fista"):
                delattr(model, "_quantile_cv_async_fista")
        return model

    def _uses_glm_sparse_path(self, penalty_name, cv_solver):
        penalty_name = str(penalty_name).lower()
        cv_solver = str(cv_solver).lower()
        return (
            (
                (self.loss == "poisson" and penalty_name in ("l1", "elasticnet", "en"))
                or self.loss in ("gamma", "inverse_gaussian", "tweedie")
                or (self.loss == "negative_binomial" and cv_solver == "fista_bb")
            )
            and penalty_name in ("l1", "elasticnet", "en")
            and cv_solver in ("auto", "fista", "fista_bb")
        )

    def _best_index_from_scores(self, mean_scores, alpha_grid, cv_solver):
        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        loss_name = str(self.loss).lower()
        if loss_name == "poisson" and penalty_name in ("l1", "elasticnet", "en"):
            # Poisson sparse CV curves can be nearly flat at the low-alpha end.
            # CPU/CuPy/Torch validation scores may differ at ~1e-7 from
            # backend-level summation order, so treat those as ties and keep
            # selection deterministic toward stronger regularization.
            return _nanargmin_prefer_larger_alpha(
                mean_scores,
                alpha_grid,
                rel_tol=5e-7,
                abs_tol=1e-6,
            )
        if self._uses_glm_sparse_path(penalty_name, cv_solver):
            return _nanargmin_prefer_larger_alpha(
                mean_scores,
                alpha_grid,
                rel_tol=5e-6,
                abs_tol=1e-7,
            )
        return _nanargmin_prefer_larger_alpha(mean_scores, alpha_grid)

    def _compute_cv_scores(
        self,
        X,
        y,
        alpha_grid,
        cv_device,
        folds,
        sample_weight=None,
        max_iter=None,
        tol=None,
        strict=True,
    ):
        """Compute CV scores for exactly the supplied alpha grid."""
        from statgpu.linear_model.penalized._base import PenalizedGeneralizedLinearModel

        alpha_grid = np.asarray(alpha_grid, dtype=np.float64).ravel()
        n_alphas = len(alpha_grid)
        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        loss_name = str(self.loss).lower()
        device_name = _device_to_name(cv_device)
        max_iter = int(self._max_iter if max_iter is None else max_iter)
        tol = self._tol if tol is None else tol

        # ── Fast path: Ridge eigendecomposition (CPU only, unweighted) ──
        _is_gpu_cv_device = device_name in ("cuda", "torch")
        if loss_name == "squared_error" and penalty_name == "l2" and sample_weight is None and not _is_gpu_cv_device:
            all_scores = np.full((len(folds), n_alphas), np.nan)
            for fold_idx, (train_idx, val_idx) in enumerate(folds):
                X_train = _slice_rows(X, train_idx)
                y_train = _slice_rows(y, train_idx)
                X_val = _slice_rows(X, val_idx)
                y_val = _slice_rows(y, val_idx)
                try:
                    mse, _, _ = self._solve_ridge_fold_batch(
                        X_train, y_train, X_val, y_val, alpha_grid,
                    )
                    all_scores[fold_idx, :] = mse
                except Exception as e:
                    _raise_unless_recoverable_cv_path_failure(e)
                    warnings.warn(
                        f"Ridge eig batch failed for fold {fold_idx}: {e}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            return all_scores

        sort_idx = np.argsort(-alpha_grid)
        alpha_sorted = alpha_grid[sort_idx]
        all_scores = np.full((len(folds), n_alphas), np.nan)
        cv_solver = self._solver_for_cv(cv_device, X=X)

        # ── Fast path: fold-batched CV (all folds at once, GPU only) ──
        use_fold_batch = (
            not strict
            and loss_name in _FOLD_BATCH_CONFIGS
            and penalty_name in ("l1", "elasticnet", "en")
            and device_name in ("torch", "cuda")
        )
        if use_fold_batch:
            try:
                path = _glm_sparse_cv_folds(
                    X, y, folds, alpha_sorted, penalty_name, self.l1_ratio,
                    max_iter, tol, loss_name, device_name,
                    sample_weight=sample_weight,
                    loss_kwargs=getattr(self, '_loss_kwargs', None),
                    penalty_kwargs=getattr(self, '_penalty_kwargs', None),
                )
                if path is not None and path["scores"] is not None:
                    all_scores[:, sort_idx] = path["scores"]
                    return all_scores
            except Exception as e:
                _raise_unless_recoverable_cv_path_failure(e)
                warnings.warn(
                    f"Fold-batched {loss_name} sparse CV failed on {device_name}; "
                    f"falling back to per-fold path: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        # ── Per-fold dispatch table ──
        # Each entry: (condition_fn, path_fn)
        # condition_fn(loss_name, penalty_name, cv_solver, strict) -> bool
        # path_fn(X_train, y_train, alpha_sorted, ..., X_val, y_val, sw_train, sw_val) -> dict or None

        def _cond_scad_mcp(loss_name, penalty_name, cv_solver, strict):
            return (
                loss_name != "quantile"
                and penalty_name in ("scad", "mcp")
                and (loss_name == "squared_error" or not strict)
            )

        def _path_scad_mcp(X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                           max_iter, tol, cv_device, X_val, y_val, sw_train, sw_val):
            return _scad_mcp_cv_path(
                loss_name, X_train, y_train, alpha_sorted, penalty_name,
                l1_ratio, max_iter, tol, cv_device,
                X_val=X_val, y_val=y_val, sample_weight=sw_train,
                val_sample_weight=sw_val,
            )

        def _cond_logistic(loss_name, penalty_name, cv_solver, strict):
            return loss_name == "logistic" and penalty_name in ("l1", "elasticnet", "en")

        def _path_logistic(X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                           max_iter, tol, cv_device, X_val, y_val, sw_train, sw_val):
            return _logistic_sparse_cv_path(
                X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                max_iter, tol, cv_device,
                X_val=X_val, y_val=y_val, sample_weight=sw_train,
                val_sample_weight=sw_val, return_path=False,
            )

        def _cond_squared(loss_name, penalty_name, cv_solver, strict):
            return loss_name == "squared_error" and penalty_name in ("l1", "elasticnet", "en")

        def _path_squared(X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                          max_iter, tol, cv_device, X_val, y_val, sw_train, sw_val):
            return _squared_error_sparse_cv_path(
                X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                max_iter, tol, cv_device,
                X_val=X_val, y_val=y_val, sample_weight=sw_train,
                val_sample_weight=sw_val, return_path=False,
            )

        def _cond_glm_sparse(loss_name, penalty_name, cv_solver, strict):
            return self._uses_glm_sparse_path(penalty_name, cv_solver)

        def _path_glm_sparse(X_train, y_train, alpha_sorted, penalty_name, l1_ratio,
                             max_iter, tol, cv_device, X_val, y_val, sw_train, sw_val):
            return _glm_sparse_cv_path(
                loss_name, X_train, y_train, alpha_sorted, penalty_name,
                l1_ratio, max_iter, tol, cv_device,
                X_val=X_val, y_val=y_val, sample_weight=sw_train,
                val_sample_weight=sw_val, return_path=False,
                solver_name=cv_solver, cv_mode=not strict,
            )

        _per_fold_paths = [
            (_cond_scad_mcp,    _path_scad_mcp),
            (_cond_logistic,    _path_logistic),
            (_cond_squared,     _path_squared),
            (_cond_glm_sparse,  _path_glm_sparse),
        ]

        # Pre-check which paths are active for this loss/penalty combo
        active_paths = [(cond, path_fn) for cond, path_fn in _per_fold_paths
                        if cond(loss_name, penalty_name, cv_solver, strict)]

        # ── Per-fold loop ──
        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            X_train = _slice_rows(X, train_idx)
            y_train = _slice_rows(y, train_idx)
            X_val = _slice_rows(X, val_idx)
            y_val = _slice_rows(y, val_idx)
            sw_train = _slice_rows(sample_weight, train_idx) if sample_weight is not None else None
            sw_val = _slice_rows(sample_weight, val_idx) if sample_weight is not None else None

            # Try each specialized path in order
            fold_handled = False
            for cond_fn, path_fn in active_paths:
                try:
                    path = path_fn(
                        X_train, y_train, alpha_sorted, penalty_name,
                        self.l1_ratio, max_iter, tol, cv_device,
                        X_val=X_val, y_val=y_val,
                        sw_train=sw_train, sw_val=sw_val,
                    )
                    if path is not None and path["scores"] is not None:
                        all_scores[fold_idx, sort_idx] = path["scores"]
                        fold_handled = True
                        break
                except Exception as e:
                    _raise_unless_recoverable_cv_path_failure(e)
                    warnings.warn(
                        f"{path_fn.__name__} failed for {loss_name}+{penalty_name} "
                        f"fold {fold_idx}: {e}",
                        RuntimeWarning,
                        stacklevel=2,
                    )
                    continue

            if fold_handled:
                continue

            # ── General fallback: model.fit() per alpha ──
            self._cv_fold_general(
                all_scores, fold_idx, sort_idx, alpha_sorted,
                loss_name, cv_device, cv_solver, strict,
                X_train, y_train, X_val, y_val,
                sw_train, sw_val, max_iter, tol,
            )

        return all_scores

    def _cv_fold_general(
        self, all_scores, fold_idx, sort_idx, alpha_sorted,
        loss_name, cv_device, cv_solver, strict,
        X_train, y_train, X_val, y_val,
        sw_train, sw_val, max_iter, tol,
    ):
        """General per-fold CV path: model.fit() per alpha with warm-start."""
        from statgpu.linear_model.penalized._base import PenalizedGeneralizedLinearModel
        from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name
        from statgpu.penalties import Penalty

        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        device_name = _device_to_name(cv_device)

        X_val_np = _to_numpy(X_val).astype(np.float64)
        y_val_np = _to_numpy(y_val).astype(np.float64).ravel()
        loss_fn = _resolve_loss_name(loss_name)

        # Warm-start from previous alpha for all penalty types.
        # For SCAD/MCP on non-squared-error: use LLA path CV instead of warm-start.
        use_warm_start = True
        use_lla_path_cv = (
            not strict
            and loss_name not in ("squared_error", "quantile")
            and penalty_name in ("scad", "mcp")
        )

        # Transfer to GPU if needed
        if device_name in ("cuda", "torch"):
            fold_backend = _backend_name_for_cv_device(cv_device)
            X_train_fit = _to_backend_float64(X_train, fold_backend)
            y_train_fit = _to_backend_float64(y_train, fold_backend)
            sw_train_fit = _to_backend_float64(sw_train, fold_backend) if sw_train is not None else None
        else:
            X_train_fit = X_train
            y_train_fit = y_train
            sw_train_fit = sw_train

        # Precompute a Gram cache only for solver paths that consume it.
        if _should_build_squared_error_cv_cache(
            loss_name, penalty_name, cv_solver, device_name
        ):
            cv_cache, L_np = self._build_cv_cache(
                loss_name, device_name, X_train, y_train, sw_train
            )
        else:
            cv_cache, L_np = None, None

        child_penalty = (
            copy.deepcopy(self.penalty)
            if isinstance(self.penalty, Penalty)
            else self.penalty
        )
        if isinstance(child_penalty, Penalty) and hasattr(child_penalty, "alpha"):
            child_penalty.alpha = float(alpha_sorted[0])
        model = PenalizedGeneralizedLinearModel(
            loss=loss_name, penalty=child_penalty, alpha=alpha_sorted[0],
            l1_ratio=self.l1_ratio, device=cv_device, compute_inference=False,
            max_iter=max_iter, tol=tol, solver=cv_solver,
            loss_kwargs=getattr(self, '_loss_kwargs', None),
            penalty_kwargs=getattr(self, '_penalty_kwargs', None),
        )
        if _uses_quantile_async_sparse_fista(
            loss_name,
            penalty_name,
            cv_device,
            cv_solver,
        ):
            model._quantile_cv_async_fista = True
        if cv_cache is not None:
            model._cv_cache = cv_cache
            model._preserve_cv_cache = True
        if L_np is not None and L_np > 0:
            model.lipschitz_L = L_np

        # LLA path for SCAD/MCP
        if use_lla_path_cv:
            try:
                model.alpha = float(alpha_sorted[-1])
                if isinstance(model.penalty, Penalty) and hasattr(model.penalty, "alpha"):
                    model.penalty.alpha = float(alpha_sorted[-1])
                if hasattr(model, "_penalty") and model._penalty is not None:
                    model._penalty.alpha = float(alpha_sorted[-1])
                model._cv_alpha_path = np.asarray(alpha_sorted, dtype=np.float64)
                model.fit(X_train_fit, y_train_fit, sample_weight=sw_train_fit)
                path = getattr(model, "_cv_path_results", None)
                if path is not None:
                    path_alphas = np.asarray(path["alpha"], dtype=np.float64)
                    path_coefs = np.asarray(path["coef"], dtype=np.float64)
                    path_intercepts = np.asarray(path["intercept"], dtype=np.float64)
                    for alpha_idx_sorted, alpha in enumerate(alpha_sorted):
                        matches = np.flatnonzero(np.isclose(path_alphas, float(alpha), rtol=1e-10, atol=1e-14))
                        if matches.size == 0:
                            continue
                        path_idx = int(matches[-1])
                        val_loss = _evaluate_loss_numpy(
                            loss_name, loss_fn, X_val_np, y_val_np,
                            path_coefs[path_idx], float(path_intercepts[path_idx]),
                            True, sample_weight=sw_val,
                        )
                        all_scores[fold_idx, sort_idx[alpha_idx_sorted]] = val_loss
                    for attr in ("_cv_alpha_path", "_cv_path_results", "_cv_cache", "_preserve_cv_cache"):
                        if hasattr(model, attr): delattr(model, attr)
                    return
                else:
                    # path is None — cleanup LLA state only; _cv_cache and
                    # _preserve_cv_cache are still needed for the warm-start fallback.
                    for attr in ("_cv_alpha_path", "_cv_path_results"):
                        if hasattr(model, attr): delattr(model, attr)
            except Exception as exc:
                _raise_unless_recoverable_cv_path_failure(exc)
                # Same as path-is-None: keep _cv_cache for warm-start fallback.
                for attr in ("_cv_alpha_path", "_cv_path_results"):
                    if hasattr(model, attr): delattr(model, attr)

        # Warm-started alpha loop: fit per alpha, collect coefs for batch eval
        prev_coef = None
        prev_intercept = None
        fitted_coefs = []  # (alpha_idx_sorted, coef_np, intercept)
        for alpha_idx_sorted, alpha in enumerate(alpha_sorted):
            try:
                if cv_cache is not None:
                    model._cv_cache = cv_cache
                model.alpha = alpha
                if isinstance(model.penalty, Penalty) and hasattr(model.penalty, "alpha"):
                    model.penalty.alpha = float(alpha)
                if hasattr(model, "_penalty") and model._penalty is not None:
                    model._penalty.alpha = alpha
                if use_warm_start and prev_coef is not None:
                    model._init_coef = np.asarray(prev_coef, dtype=np.float64)
                    model._init_intercept = prev_intercept
                else:
                    model._init_coef = None
                    model._init_intercept = None
                model.fit(
                    X_train_fit,
                    y_train_fit,
                    sample_weight=sw_train_fit,
                )

                coef_np = _to_numpy(model.coef_).ravel()
                intercept = float(model.intercept_)
                fitted_coefs.append((alpha_idx_sorted, coef_np.copy(), intercept))
                prev_coef = coef_np.copy()
                prev_intercept = intercept
            except Exception as exc:
                _raise_unless_recoverable_cv_candidate_failure(exc)
                orig_idx = sort_idx[alpha_idx_sorted]
                all_scores[fold_idx, orig_idx] = np.nan
                logger.warning(
                    "CV fold %d, alpha_idx %d (alpha=%.6g) fit failed: %s",
                    fold_idx, orig_idx, alpha_sorted[alpha_idx_sorted], exc,
                )

        # Batch validation: one GEMM for all fitted alphas
        # Pre-build loss-specific params
        _loss_params = {}
        if loss_name == "negative_binomial":
            _loss_params["alpha"] = float(getattr(loss_fn, "alpha", _NB_ALPHA_DEFAULT))
        elif loss_name == "tweedie":
            _loss_params["power"] = float(getattr(loss_fn, "power", _TWEEDIE_POWER_DEFAULT))

        if fitted_coefs:
            idxs = np.array([fc[0] for fc in fitted_coefs])
            coef_mat = np.column_stack([fc[1] for fc in fitted_coefs])  # (n_features, n_fitted)
            intercepts = np.array([fc[2] for fc in fitted_coefs])  # (n_fitted,)
            eta_mat = X_val_np @ coef_mat + intercepts[np.newaxis, :]  # (n_val, n_fitted)

            # Evaluate loss per alpha
            sw = np.asarray(_to_numpy(sw_val), dtype=np.float64).ravel() if sw_val is not None else None
            per_sample_loss = None

            if loss_name == "squared_error":
                # Direct batch computation: squared residual
                per_sample_loss = (y_val_np[:, np.newaxis] - eta_mat) ** 2
            else:
                # GLM losses: use registry
                entry = _LOSS_EVAL_DISPATCH.get(loss_name)
                if entry is not None:
                    per_sample_fn, _ = entry
                    per_sample_loss = per_sample_fn(eta_mat, y_val_np[:, np.newaxis], **_loss_params)

            if per_sample_loss is not None:
                if sw is not None:
                    w_sum = float(np.sum(sw))
                    if w_sum > 0:
                        scores_fitted = np.sum(sw[:, np.newaxis] * per_sample_loss, axis=0) / w_sum
                    else:
                        scores_fitted = np.mean(per_sample_loss, axis=0)
                else:
                    scores_fitted = np.mean(per_sample_loss, axis=0)
                for i, alpha_idx_sorted in enumerate(idxs):
                    orig_idx = sort_idx[alpha_idx_sorted]
                    all_scores[fold_idx, orig_idx] = float(scores_fitted[i])

        if hasattr(model, "_cv_cache"): del model._cv_cache
        if hasattr(model, "_preserve_cv_cache"): del model._preserve_cv_cache

    def _build_cv_cache(self, loss_name, device_name, X_train, y_train, sw_train):
        """Precompute XtX/Xty for squared-error GPU cache. Returns (cache_dict, L_np)."""
        if loss_name != "squared_error" or device_name not in ("cuda", "torch"):
            return None, None
        X_train_np = _to_numpy(X_train).astype(np.float64)
        y_train_np = _to_numpy(y_train).astype(np.float64).ravel()
        n_tr, _ = X_train_np.shape
        sw_np = _to_numpy(sw_train).astype(np.float64).ravel() if sw_train is not None else None
        if sw_np is not None:
            w_sum = float(sw_np.sum())
            X_mean_np = np.average(X_train_np, axis=0, weights=sw_np)
            y_mean_np = float(np.average(y_train_np, weights=sw_np))
            Xc_np = X_train_np - X_mean_np
            yc_np = y_train_np - y_mean_np
            sqrt_w = np.sqrt(sw_np)
            W_Xc = Xc_np * sqrt_w[:, None]
            XtX_np = W_Xc.T @ W_Xc
            Xty_np = (Xc_np * sw_np[:, None]).T @ yc_np
            L_np = float(_max_eigval_power(XtX_np)) / max(w_sum, 1.0)
            n_effective = w_sum
        else:
            X_mean_np = np.mean(X_train_np, axis=0)
            y_mean_np = np.mean(y_train_np)
            Xc_np = X_train_np - X_mean_np
            yc_np = y_train_np - y_mean_np
            XtX_np = Xc_np.T @ Xc_np
            Xty_np = Xc_np.T @ yc_np
            L_np = float(_max_eigval_power(XtX_np)) / n_tr
            n_effective = float(n_tr)
        if device_name == "cuda":
            import cupy as cp
            cache = {"XtX": cp.asarray(XtX_np), "Xty": cp.asarray(Xty_np), "n_effective": n_effective}
        else:
            import torch
            _torch_dev = "cuda" if torch.cuda.is_available() else "cpu"
            cache = {"XtX": torch.as_tensor(XtX_np, device=_torch_dev, dtype=torch.float64),
                     "Xty": torch.as_tensor(Xty_np, device=_torch_dev, dtype=torch.float64),
                     "n_effective": n_effective}
        return cache, L_np

    def _fit_standard(self, X, y, sample_weight=None):
        """Fit scalar-response CV after public transactional setup."""
        # Normalize array-like inputs (lists, tuples, etc.) to arrays
        if not hasattr(X, 'shape'):
            X = np.asarray(X, dtype=np.float64)
        if not hasattr(y, 'shape'):
            y = np.asarray(y, dtype=np.float64)

        penalty_name = str(
            getattr(self.penalty, "name", self.penalty)
        ).lower().strip()
        if penalty_name in ("none", "null", ""):
            raise ValueError(
                "penalty='none' is non-tunable in PenalizedGLM_CV; "
                "use the corresponding direct estimator for an unpenalized fit."
            )
        # Preserve the historical pure-validation precedence for an explicit
        # grid. Only automatic grid generation does auxiliary numerical work.
        alpha_grid = None
        if self._alpha_grid_input is not None:
            alpha_grid = _normalize_scalar_alpha_grid(
                self._alpha_grid_input,
                penalty_name=penalty_name,
            )
            if alpha_grid is not None:
                alpha_grid = _validate_final_scalar_alpha_grid(alpha_grid)

        # Resolve and validate fold structure before automatic alpha-grid work.
        # Invalid custom folds, impossible cv counts, and zero fold weight mass
        # are public input errors and must fail before any auxiliary numerical
        # score/fit used only to size the candidate grid.
        n_samples = X.shape[0]
        if self.cv_splits is not None:
            effective_splits = self._materialize_cv_splits()
            folds = _validate_scalar_cv_folds(effective_splits, n_samples)
        else:
            folds = kfold_indices(n_samples, self._cv, self.random_state)
        _validate_cv_fold_weight_mass(sample_weight, folds)

        if alpha_grid is None:
            alpha_grid = self._generate_alpha_grid(
                X, y, sample_weight=sample_weight
            )
            alpha_grid = _validate_final_scalar_alpha_grid(alpha_grid)

        self.alpha_grid_ = alpha_grid
        n_alphas = len(alpha_grid)
        cv_device = self._effective_cv_device(
            X, penalty_name, n_alphas, n_folds=len(folds)
        )
        cv_solver = self._solver_for_cv(cv_device, X=X)
        self.cv_strategy_ = self._cv_strategy
        self.cv_selected_device_ = _device_to_name(cv_device)
        all_scores_stage1 = None
        mean_scores_stage1 = None
        refined_mask = np.ones(n_alphas, dtype=bool)

        if self._cv_strategy == "two_stage":
            if not self._acknowledge_approx:
                warnings.warn(
                    "PenalizedGLM_CV(cv_strategy='two_stage') uses relaxed CV "
                    "solves to screen the alpha grid before strict refinement. "
                    "The final refit still uses the original max_iter and tol. "
                    "Pass acknowledge_approx=True to silence this warning.",
                    ApproximateCVWarning,
                    stacklevel=2,
                )
            stage1_max_iter = min(int(self._max_iter), max(50, int(self._max_iter) // 4))
            stage1_tol = max(float(self._tol) * 10.0, 1e-4)
            all_scores_stage1 = self._compute_cv_scores(
                X,
                y,
                alpha_grid,
                cv_device,
                folds,
                sample_weight=sample_weight,
                max_iter=stage1_max_iter,
                tol=stage1_tol,
                strict=False,
            )
            mean_scores_stage1 = _finite_column_mean(all_scores_stage1)
            refined_mask = _two_stage_candidate_mask(
                mean_scores_stage1,
                refine_top_k=self._refine_top_k,
            )
            if self.loss == "squared_error" and penalty_name in ("scad", "mcp"):
                refined_mask[:] = True
            if not np.any(refined_mask):
                refined_mask[:] = True

            refined_alpha_grid = alpha_grid[refined_mask]
            refined_scores = self._compute_cv_scores(
                X,
                y,
                refined_alpha_grid,
                cv_device,
                folds,
                sample_weight=sample_weight,
                max_iter=self._max_iter,
                tol=self._tol,
                strict=True,
            )
            refined_mean = _finite_column_mean(refined_scores)
            if (
                not np.any(np.isfinite(refined_mean))
                and not np.all(refined_mask)
            ):
                warnings.warn(
                    "Two-stage strict refinement produced no finite candidate; "
                    "retrying the full alpha grid with strict solves.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                refined_mask[:] = True
                refined_alpha_grid = alpha_grid
                refined_scores = self._compute_cv_scores(
                    X,
                    y,
                    refined_alpha_grid,
                    cv_device,
                    folds,
                    sample_weight=sample_weight,
                    max_iter=self._max_iter,
                    tol=self._tol,
                    strict=True,
                )
                all_scores = np.array(refined_scores, copy=True)
                mean_scores = _finite_column_mean(all_scores)
                refined_mean = mean_scores
                refined_best = self._best_index_from_scores(
                    refined_mean,
                    refined_alpha_grid,
                    cv_solver,
                )
                best_idx = int(refined_best)
            elif not np.any(np.isfinite(refined_mean)):
                all_scores = np.array(refined_scores, copy=True)
                mean_scores = refined_mean
                refined_best = self._best_index_from_scores(
                    refined_mean,
                    refined_alpha_grid,
                    cv_solver,
                )
                best_idx = int(refined_best)
            else:
                all_scores = np.array(all_scores_stage1, copy=True)
                all_scores[:, refined_mask] = refined_scores
                mean_scores = _finite_column_mean(all_scores)
                refined_best = self._best_index_from_scores(
                    refined_mean,
                    refined_alpha_grid,
                    cv_solver,
                )
                best_idx = int(np.flatnonzero(refined_mask)[refined_best])
        else:
            all_scores = self._compute_cv_scores(
                X,
                y,
                alpha_grid,
                cv_device,
                folds,
                sample_weight=sample_weight,
                max_iter=self._max_iter,
                tol=self._tol,
                strict=True,
            )
            mean_scores = _finite_column_mean(all_scores)
            best_idx = self._best_index_from_scores(mean_scores, alpha_grid, cv_solver)

        best_alpha = float(alpha_grid[best_idx])
        self.alpha_ = best_alpha
        # sklearn convention: best_score_ is negative loss (higher is better)
        self.best_score_ = -float(mean_scores[best_idx])
        self.cv_results_ = {
            "alpha": alpha_grid,
            "mean_score": mean_scores,
            "all_scores": all_scores,
            "device_sizing_fold_count": len(folds),
            "cv_strategy_": self.cv_strategy_,
            "cv_selected_device_": self.cv_selected_device_,
            "mean_score_stage1": mean_scores_stage1,
            "all_scores_stage1": all_scores_stage1,
            "refined_mask": refined_mask,
        }

        self.estimator_ = self._refit_best(X, y, best_alpha, sample_weight=sample_weight)
        self.coef_ = self.estimator_.coef_
        self.intercept_ = self.estimator_.intercept_

        self._fitted = True
        return self

    def fit(self, X, y, sample_weight=None):
        """Fit with a dedicated survival path and transactional state."""
        self._reset_cv_fit_state()
        try:
            if str(self.loss).lower() == "cox_ph":
                from ._penalized_cox_cv import fit_penalized_cox_cv

                return fit_penalized_cox_cv(
                    self, X, y, sample_weight=sample_weight
                )
            from statgpu.linear_model.penalized._fit_mixin import _resolve_loss_name
            from statgpu.glm_core._validation import (
                validate_glm_design_matrix,
                validate_glm_sample_weight,
            )

            validated_X = validate_glm_design_matrix(X)
            resolved_loss = _resolve_loss_name(
                self.loss,
                loss_kwargs=getattr(self, "_loss_kwargs", None),
            )
            if hasattr(resolved_loss, "validate_response"):
                y = resolved_loss.validate_response(y)
                if int(y.shape[0]) != int(validated_X.shape[0]):
                    raise ValueError("Response length must match the number of X rows.")
            if sample_weight is not None:
                sample_weight = validate_glm_sample_weight(
                    sample_weight, validated_X.shape[0]
                )
            return self._fit_standard(X, y, sample_weight=sample_weight)
        except Exception:
            self._reset_cv_fit_state()
            raise

    def predict(self, X):
        """Predict using the refit estimator with the best alpha."""
        if not getattr(self, '_fitted', False):
            raise RuntimeError("PenalizedGLM_CV is not fitted yet. Call fit() first.")
        return self.estimator_.predict(X)

    def score(self, X, y, sample_weight=None):
        """Return the score on the given data.

        For scalar-response fits, delegates to the refit estimator's
        response-scale R² score. This includes Quantile CV; it does not return
        pinball loss or a deviance pseudo-R². For ``cox_ph``, delegates to
        the final penalized Cox concordance score.

        Note: ``best_score_`` is negative CV loss (sklearn convention),
        while scalar ``score()`` returns response-scale R². These are
        different metrics.
        """
        if not getattr(self, '_fitted', False):
            raise RuntimeError("PenalizedGLM_CV is not fitted yet. Call fit() first.")
        return self.estimator_.score(X, y, sample_weight=sample_weight)
