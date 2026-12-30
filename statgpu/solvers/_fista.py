"""FISTA solver with backtracking line search.

minimize: loss(X, y, w) + penalty(w)

Supports numpy / cupy / torch backends via auto-detection.
"""

from __future__ import annotations

__all__ = ["fista_solver"]

import math
import warnings
import numpy as np
from statgpu.backends import _resolve_backend, _to_numpy
from statgpu.backends._utils import _to_float_scalar, _get_xp
from statgpu.backends._array_ops import (
    _abs_sum_dev,
    _clip_grad_on_device,
    _copy_arr,
    _dot_dev,
    _norm2_dev,
    _sum_sq_dev,
    _sync_scalars,
    _zeros,
    _max_eigval_power,
    _psd_spectral_upper_bound,
    _xp_asarray,
)
from ._convergence import ConvergenceWarning
from ._constants import (
    _SLACK_TOLERANCE,
    _DIVERGE_COEF_NORM_CAP,
    _LIPSCHITZ_SAFETY_LOGISTIC_CV,
    _GRAD_CLIP_COEF_FACTOR,
    _GRAD_CLIP_ABS_FLOOR,
    _GRAD_CLIP_MAX,
    _QUANTILE_ASYNC_MOMENTUM_BETA_CAP,
    _QUANTILE_ASYNC_STALL_CHECKS,
    _QUANTILE_ASYNC_STEP_CONTRACTION_FACTOR,
)
from ._utils import (
    _validate_sample_weight,
    _as_backend_vector,
    _call_with_weight,
    _nesterov_update,
    _penalty_name,
    _smooth_penalty_lipschitz,
    _abs_mean_max,
    _external_warning_stacklevel,
    _tracking_penalty_value,
)


def _weighted_gram_lipschitz(XtWX, loss=None):
    """Return the loss-consistent safe step scale for a weighted Gram matrix."""
    scale = _psd_spectral_upper_bound(XtWX)
    if str(getattr(loss, "name", "") or "").lower() == "quantile":
        tau = float(getattr(loss, "_tau", getattr(loss, "quantile", 0.5)))
        scale *= max(tau, 1.0 - tau)
    return scale


def _sample_weight_dtype_for_design(X, backend):
    """Preserve fractional analytic weights for integral/boolean designs."""
    dtype = getattr(X, "dtype", None)
    if backend == "torch":
        import torch

        return dtype if getattr(dtype, "is_floating_point", False) else torch.float64
    try:
        kind = np.dtype(dtype).kind
    except (TypeError, ValueError):
        kind = "f"
    return dtype if kind in "fc" else np.float64


def _feature_penalty_width(penalty, n_features):
    """Feature-only penalty width mirroring ``_tracking_penalty_value``.

    ``SelectivePenalty`` exposes ``_p`` (penalized feature count, excluding the
    trailing intercept); ``_FeatureOnlySparsePenalty`` exposes ``n_features``;
    plain penalties cover the whole coefficient vector. The batched tracking
    reduction must slice the same coordinates as the synchronized fallback.
    """
    width = getattr(penalty, "n_features", None)
    if width is None:
        width = getattr(penalty, "_p", n_features)
    return int(width)


def fista_solver(
    loss,
    penalty,
    X,
    y,
    max_iter: int = 1000,
    tol: float = 1e-4,
    init_coef=None,
    sample_weight=None,
    lipschitz_L: float | None = None,
    cv_mode: bool = False,
) -> tuple:
    """General FISTA solver with backtracking line search.

    Supports numpy / cupy / torch backends via auto-detection of X.

    Parameters
    ----------
    loss : LossBase
        Loss function with gradient(), lipschitz(), preprocess(), value().
    penalty : Penalty
        Penalty with proximal().
    X : array
        Design matrix (numpy/cupy/torch).
    y : array
        Target (numpy/cupy/torch).
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance.
    init_coef : array, optional
        Initial coefficient vector.
    sample_weight : array, optional
        Per-sample weights. Supported for paths using LossBase.fused_value_and_gradient.
        Converted to backend-native array at solver entry to prevent device mismatch.
    cv_mode : bool, default=False
        Private CV fast path: keeps the same update rule but checks objective
        and convergence less often on GPU non-smooth GLM paths.

    Returns
    -------
    coef : array
        Fitted coefficients (same backend as X).
    n_iter : int
        Number of iterations.
    """
    backend = _resolve_backend("auto", X)

    # QuantileLoss.preprocess() is intentionally a no-op. Normalize its public
    # low-level inputs here so mixed host/device responses follow X and
    # integral/bool designs do not perform Gram/Lipschitz arithmetic in an
    # integer dtype. Preserve existing floating design dtypes.
    if str(getattr(loss, "name", "") or "").lower() == "quantile":
        xp = _get_xp(backend)
        if backend == "torch":
            import torch
            target_dtype = (
                X.dtype
                if torch.is_tensor(X) and torch.is_floating_point(X)
                else torch.float64
            )
        else:
            dtype = getattr(X, "dtype", None)
            if dtype is None and backend == "numpy":
                dtype = np.asarray(X).dtype
            try:
                design_kind = np.dtype(dtype).kind
            except (TypeError, ValueError):
                design_kind = "f"
            target_dtype = dtype if design_kind in "fc" else xp.float64
        X = _xp_asarray(X, target_dtype, X)
        y = _xp_asarray(y, target_dtype, X)

    X_proc, y_proc = loss.preprocess(X, y)
    # Validate before any weighted Lipschitz or matrix operation so direct
    # solver callers receive the public contract error rather than a backend
    # broadcast, NaN, or device-mismatch failure.
    _validate_sample_weight(sample_weight, X_proc.shape[0])
    _is_quadratic = getattr(loss, '_is_quadratic', False)
    # Momentum control via loss class attributes:
    #   _momentum_beta_cap: if set, cap Nesterov beta at this value
    #   _skip_momentum: if True, disable momentum entirely
    # Conservative momentum (cap beta at 0.5) for exp-link families and
    # for logistic/gamma with non-smooth penalties.  Logistic/gamma with
    # smooth penalties (none, l2) benefit from full Nesterov acceleration.
    _momentum_beta_cap = getattr(loss, '_momentum_beta_cap', None)
    _skip_momentum = getattr(loss, '_skip_momentum', False)

    n_features = X_proc.shape[1]
    if init_coef is not None:
        coef = _as_backend_vector(init_coef, backend, X_proc)
    else:
        coef = _zeros(n_features, backend, ref_tensor=X_proc)

    y_k = _copy_arr(coef)
    t_k = 1.0

    # Divergence detection: track best objective for recovery
    _obj_best_fista = float('inf')
    _coef_best_fista = None

    # Objective stability tracking for adaptive penalty convergence
    _obj_prev_f = float('inf')
    _obj_stable_count = 0

    # Initial Lipschitz: default to zero (safe for exp-link warm starts),
    # but allow losses to request evaluation at the provided init to avoid
    # degenerate curvature from eta=0 clipping.
    _cached_XtWX_weighted = None  # populated in Lipschitz block, used in GPU loop
    if lipschitz_L is not None and lipschitz_L > 0:
        L = lipschitz_L
    else:
        if getattr(loss, '_lipschitz_at_init', False):
            _lip_coef = _copy_arr(coef)
        else:
            _lip_coef = _zeros(n_features, backend, ref_tensor=X_proc)
        if sample_weight is not None:
            # Weighted Lipschitz: eigenvalue of X' diag(w) X / sum(w)
            _xp_mod = _get_xp(backend)
            # Ensure sample_weight is on same backend/device as X_proc
            _sw = _xp_asarray(
                sample_weight,
                _sample_weight_dtype_for_design(X_proc, backend),
                X_proc,
            )
            sw_sum = _to_float_scalar(_xp_mod.sum(_sw))
            sw_col = _sw[:, None] if _sw.ndim == 1 else _sw
            XtWX = X_proc.T @ (X_proc * sw_col) / sw_sum
            L = _weighted_gram_lipschitz(XtWX, loss=loss)
            if L <= 0:
                L = 1.0
            # Cache for periodic recomputation in the loop (X and weights are constant)
            _cached_XtWX_weighted = XtWX
        else:
            L = loss.lipschitz(X_proc, _lip_coef, y=y_proc)
            _cached_XtWX_weighted = None
    if L <= 0:
        L = 1.0
    # Add smooth penalty Lipschitz contribution (e.g. l2 penalty gradient
    # alpha*coef has Lipschitz constant alpha).  Without this, the step
    # size 1/L is too large, causing oscillation near the optimum.
    _smooth_lip = _smooth_penalty_lipschitz(penalty)
    if _smooth_lip > 0:
        L = L + _smooth_lip
    # For GLM losses with exp link (Poisson, etc.), mu at coef=0
    # is ~1, but mu near the optimum ≈ y.  Scale Lipschitz up by a
    # geometric-mean factor to avoid oversized first steps that cause
    # divergence on non-smooth penalties (scad, mcp, etc.).
    # Logistic now uses iterate-dependent Lipschitz, so y-scaling applies.
    # Gamma's expected Fisher Hessian X'X/n underestimates
    # true curvature by ~mean(y), so y-scaling IS needed.
    _skip_y_scaling = getattr(loss, '_lipschitz_uses_y', False)
    _y_scale = 1.0  # default; overridden below for families that need it
    if not _is_quadratic and not _skip_y_scaling:
        _y_mean, _y_max = _abs_mean_max(y_proc, backend)
        _y_scale = max(1.0, _y_mean, np.sqrt(_y_mean * _y_max))
        if _y_scale > 1.0:
            L = L * _y_scale

    # Loss-specific Lipschitz safety factors (from loss class attributes)
    _lip_safety = getattr(loss, '_lipschitz_safety', 1.0)
    if _lip_safety > 1.0:
        L = L * _lip_safety
    # Additional safety for CV mode (from loss class attribute)
    _lip_safety_cv = getattr(loss, '_lipschitz_safety_cv', _LIPSCHITZ_SAFETY_LOGISTIC_CV if cv_mode else 1.0)
    if cv_mode and _lip_safety_cv > 1.0:
        L = L * _lip_safety_cv
    # Async GPU loop: skip backtracking, deferred checks.
    # For non-smooth penalties (l1, elasticnet, scad, mcp, adaptive, group):
    #   - Quadratic losses (squared_error): Lipschitz is exact, fixed step is optimal
    #   - GLM losses: use 3x safety factor on Lipschitz, no backtracking
    # Smooth penalties (l2, none) need backtracking for GLM losses.
    n_samples = X_proc.shape[0]
    _pen_name_lower = _penalty_name(penalty)
    _non_smooth = _pen_name_lower not in ("none", "null", "l2", "")
    _is_smooth_objective = (
        bool(getattr(loss, "smooth_gradient", True))
        and not _non_smooth
    )
    _gpu_excluded = getattr(loss, '_gpu_loop_excluded', False) and not cv_mode
    # Async GPU loop: skip backtracking, use fixed step size.
    # For squared_error + non-smooth penalties, Lipschitz is exact → no backtracking needed.
    # For GLM losses, only enabled in CV mode (backtracking needed for safety).
    _use_gpu_loop = (
        backend in ("torch", "cupy")
        and _non_smooth
        and (cv_mode or _is_quadratic)
        and not _gpu_excluded
    )
    _is_gpu = backend in ("torch", "cupy")
    _conv_interval = 3
    _div_interval = 5
    _lip_interval = 5
    if _use_gpu_loop:
        _conv_interval = 10
        _div_interval = 25
        _lip_interval = 25
    _loss_name_lower = str(getattr(loss, "name", "") or "").lower()
    _quantile_async_nonsmooth = (
        _use_gpu_loop
        and _loss_name_lower == "quantile"
        and _non_smooth
    )
    _quantile_gpu_every_iter_check = (
        _is_gpu
        and _loss_name_lower == "quantile"
        and not _non_smooth
        and not _is_smooth_objective
    )
    _quantile_gpu_l2_alpha = 0.0
    _quantile_gpu_l2_width = n_features
    if _quantile_gpu_every_iter_check:
        # Smooth-penalty Quantile still has a non-smooth pinball loss. Match
        # CPU every-iteration best-accepted/objective-stability semantics so
        # accelerator backends do not stop at a different accepted kink.
        #
        # Performance note: the backtracking Armijo test already requires one
        # host-visible scalar decision per trial. The loop below batches the
        # accepted trial's objective/coefficient-change, coefficient norm when
        # needed, and L2 tracking value into that same synchronization, so this
        # does not add a second per-iteration convergence synchronization.
        # The genuinely async non-smooth CV path keeps its deferred checks.
        _conv_interval = 1
        if _pen_name_lower == "l2":
            # SelectivePenalty stores the underlying L2 alpha and the number of
            # penalized feature coordinates separately from the trailing
            # unpenalized intercept. Plain L2Penalty uses all coordinates.
            _quantile_gpu_l2_alpha = float(
                getattr(
                    penalty,
                    "_alpha",
                    getattr(penalty, "alpha", 0.0),
                )
            )
            _quantile_gpu_l2_width = _feature_penalty_width(penalty, n_features)

    # Convert sample_weight to backend-native array (prevent CPU/CUDA mismatch)
    _sw_arr = None
    if sample_weight is not None:
        _xp_mod = _get_xp(backend)
        _sw_arr = _xp_asarray(
            sample_weight,
            _sample_weight_dtype_for_design(X_proc, backend),
            X_proc,
        )

    # Gram matrix optimization for squared_error on async GPU path only.
    # Precompute X'X/n and X'y/n to avoid redundant X@coef per iteration.
    _use_xtx = _is_quadratic and sample_weight is None and _use_gpu_loop
    if _use_xtx:
        _xp_mod = _get_xp(backend)
        XtX = X_proc.T @ X_proc / n_samples
        Xty = X_proc.T @ y_proc / n_samples
    else:
        XtX = None
        Xty = None

    iteration = -1  # default if max_iter=0
    converged = False
    line_search_failed = False
    _quantile_async_stall_checks = 0
    _quantile_async_step_contractions = 0
    _quantile_async_last_obj = None
    _quantile_async_last_delta = None
    _quantile_async_last_step = None
    # The dedicated sparse-CV FISTA engine caps Nesterov momentum at 0.5.
    # Match that stability contract for Quantile's generic async non-smooth
    # cv_mode path. Pinball loss is itself non-smooth, so unconstrained
    # Nesterov beta -> 1 can sustain kink oscillation under a fixed GPU step.
    # This is purely device-side scalar arithmetic and adds no synchronization.
    _effective_momentum_beta_cap = _momentum_beta_cap
    if _quantile_async_nonsmooth:
        _effective_momentum_beta_cap = (
            _QUANTILE_ASYNC_MOMENTUM_BETA_CAP
            if _effective_momentum_beta_cap is None
            else min(
                float(_effective_momentum_beta_cap),
                _QUANTILE_ASYNC_MOMENTUM_BETA_CAP,
            )
        )

    for iteration in range(max_iter):
        coef_old = _copy_arr(coef)

        # Compute gradient
        if _use_xtx and XtX is not None:
            # Gram matrix path: single matmul instead of X@coef + X.T@resid
            # XtX = X'X/n, Xty = X'y/n, so grad = XtX @ w - Xty = X'(Xw-y)/n
            grad = XtX @ y_k - Xty
            q_yk_dev = loss.value(X_proc, y_proc, y_k)
        elif sample_weight is not None:
            q_yk_dev, grad = loss.fused_value_and_gradient(
                X_proc, y_proc, y_k, sample_weight=_sw_arr
            )
        else:
            q_yk_dev, grad = loss.fused_value_and_gradient(X_proc, y_proc, y_k)

        if _use_gpu_loop:
            # -- GPU async path: all ops stay on device --
            grad = _clip_grad_on_device(grad, coef_old, backend)

            step = 1.0 / L

            # Fixed-step proximal update. The async GPU path deliberately
            # omits Armijo backtracking so ordinary iterations do not introduce
            # a host-visible branch/synchronization. Quadratic rows use their
            # exact design scale; other CV rows use their maintained safety
            # controls. Quantile's non-smooth pinball route additionally uses
            # the deferred objective-based restart/step contraction below.
            w_tilde = y_k - step * grad
            coef = penalty.proximal(w_tilde, step, backend=backend)
            _conv_dev = _abs_sum_dev(coef - coef_old)

            # ALL safety checks deferred -- no per-iteration GPU->CPU sync.
            # Finiteness + divergence + objective tracking batched together.
            if iteration > 0 and (iteration < 20 or iteration % _div_interval == 0):
                if _sw_arr is not None:
                    _obj_dev = loss.value(X_proc, y_proc, coef, sample_weight=_sw_arr)
                else:
                    _obj_dev = loss.value(X_proc, y_proc, coef)
                # One batched sync: objective and coefficient change.
                # For Quantile+L1, include the penalty tracking reduction in
                # the same sync so adaptive step control does not add a second
                # device->host boundary.
                _quantile_async_l1_alpha = (
                    float(
                        getattr(
                            penalty,
                            "_alpha",
                            getattr(penalty, "alpha", 0.0),
                        )
                    )
                    if _quantile_async_nonsmooth
                    and _pen_name_lower == "l1"
                    else None
                )
                if _quantile_async_l1_alpha is not None:
                    _quantile_async_l1_width = _feature_penalty_width(
                        penalty,
                        n_features,
                    )
                    _penalty_dev = (
                        _quantile_async_l1_alpha
                        * _abs_sum_dev(coef[:_quantile_async_l1_width])
                    )
                    _obj_val_f, _conv_f, _penalty_f = _sync_scalars(
                        _obj_dev,
                        _conv_dev,
                        _penalty_dev,
                        backend=backend,
                    )
                else:
                    _obj_val_f, _conv_f = _sync_scalars(
                        _obj_dev,
                        _conv_dev,
                        backend=backend,
                    )
                    _penalty_f = None
                _all_finite = np.isfinite(_obj_val_f)
                if not _all_finite:
                    if _coef_best_fista is not None:
                        coef = _copy_arr(_coef_best_fista)
                    else:
                        coef = _zeros(n_features, backend, ref_tensor=X_proc)
                    y_k = _copy_arr(coef)
                    t_k = 1.0
                    L = L * 2.0
                    continue
                # Track best objective (reuse the batched L1 value when
                # available so Quantile async CV does not pay another sync).
                if _penalty_f is None:
                    _penalty_f = _tracking_penalty_value(penalty, coef)
                _obj_val_f += _penalty_f
                _best_before = _obj_best_fista
                _meaningful_improvement = (
                    not np.isfinite(_best_before)
                    or _obj_val_f
                    < _best_before
                    - tol * max(abs(_obj_val_f), 1.0)
                )
                if _obj_val_f < _obj_best_fista:
                    _obj_best_fista = _obj_val_f
                    _coef_best_fista = _copy_arr(coef)
                if _quantile_async_nonsmooth:
                    _quantile_async_last_obj = float(_obj_val_f)
                    _quantile_async_last_delta = float(_conv_f)
                    _quantile_async_last_step = float(1.0 / L)
                # Convergence applies to every async loss family.  The
                # previous implementation updated this state only for quadratic
                # losses, so non-quadratic sparse CV always exhausted max_iter.
                if _conv_f < tol:
                    converged = True
                    break
                if (
                    iteration > 20
                    and abs(_obj_val_f - _obj_prev_f)
                    < tol * max(abs(_obj_val_f), 1.0)
                ):
                    _obj_stable_count += 1
                    if _obj_stable_count >= 5:
                        converged = True
                        break
                else:
                    _obj_stable_count = 0
                _obj_prev_f = _obj_val_f

                # Quantile pinball loss is non-smooth, so the generic async
                # fixed-step proximal route has no smooth-FISTA guarantee.
                # If two consecutive post-burn-in checks fail to make a
                # tolerance-scale improvement in the full objective, halve the
                # step and restart momentum. This uses only scalars already
                # synchronized by the deferred safety check; no new host sync
                # is introduced. Convergence is still decided by the existing
                # coefficient/objective criteria, not by a preset decay clock.
                if _quantile_async_nonsmooth and iteration >= 20:
                    if _meaningful_improvement:
                        _quantile_async_stall_checks = 0
                    else:
                        _quantile_async_stall_checks += 1
                    if _quantile_async_stall_checks >= _QUANTILE_ASYNC_STALL_CHECKS:
                        L *= _QUANTILE_ASYNC_STEP_CONTRACTION_FACTOR
                        _quantile_async_step_contractions += 1
                        _quantile_async_last_step = float(1.0 / L)
                        _quantile_async_stall_checks = 0
                        _obj_stable_count = 0
                        y_k = _copy_arr(coef)
                        t_k = 1.0
                        continue

                # Periodic Lipschitz recomputation (piggyback on same sync)
                # Skip for quadratic losses -- Lipschitz is constant (spectral norm of X^T X).
                # Interval matches CPU path for trajectory consistency.
                if (
                    not _is_quadratic
                    and not getattr(loss, "_lipschitz_static", False)
                    and iteration % _lip_interval == 0
                ):
                    if sample_weight is not None and _cached_XtWX_weighted is not None:
                        # Use cached weighted Gram matrix (X and weights are constant)
                        L_new = _weighted_gram_lipschitz(
                            _cached_XtWX_weighted,
                            loss=loss,
                        )
                    else:
                        L_new = loss.lipschitz(X_proc, coef, y=y_proc)
                    if L_new > 0:
                        # Re-apply y-scaling (Lipschitz at current coef may not
                        # capture the y-dependent curvature scaling applied at init)
                        if _y_scale > 1.0:
                            L_new = L_new * _y_scale
                        _safety = getattr(loss, '_lipschitz_safety', 1.0)
                        L_new *= _safety
                        if _smooth_lip > 0:
                            L_new = L_new + _smooth_lip
                        if L_new > L:
                            L = L_new
                        else:
                            L = max(L * 0.8, L_new)


        else:
            # -- CPU/GPU path with backtracking (smooth penalties) --
            # GPU optimization: batch ALL checks into ONE sync per iteration.

            step = 1.0 / L
            _q_new_dev_last = None

            # Backtracking line search
            _bt_accepted = False
            _accepted_quantile_check = None
            _accepted_quadratic_check = None
            _accepted_diff_sq_dev = None
            for _bt in range(20):
                w_tilde = y_k - step * grad
                coef_new = penalty.proximal(w_tilde, step, backend=backend)

                diff = coef_new - y_k
                if sample_weight is not None:
                    q_new_dev, _ = loss.fused_value_and_gradient(
                        X_proc, y_proc, coef_new, sample_weight=_sw_arr
                    )
                else:
                    q_new_dev = loss.value(X_proc, y_proc, coef_new)
                _q_new_dev_last = q_new_dev
                _diff_sq_dev = _sum_sq_dev(diff)
                bound_dev = q_yk_dev + _dot_dev(grad, diff) + 0.5 * L * _diff_sq_dev
                slack_dev = bound_dev + _SLACK_TOLERANCE - q_new_dev

                if _quantile_gpu_every_iter_check:
                    # Armijo already needs a host-visible scalar decision.
                    # Batch every scalar needed by the accepted trial's
                    # convergence/objective tracking into that same sync.
                    _trial_conv_dev = _abs_sum_dev(coef_new - coef_old)
                    _trial_need_norm = iteration > 10
                    _trial_penalty_dev = None
                    if _quantile_gpu_l2_alpha > 0.0:
                        _penalty_coef = coef_new[:_quantile_gpu_l2_width]
                        _trial_penalty_dev = (
                            0.5
                            * _quantile_gpu_l2_alpha
                            * _sum_sq_dev(_penalty_coef)
                        )

                    _sync_inputs = [slack_dev, q_new_dev]
                    if _trial_need_norm:
                        _sync_inputs.append(_norm2_dev(coef_new))
                    _sync_inputs.append(_trial_conv_dev)
                    if _trial_penalty_dev is not None:
                        _sync_inputs.append(_trial_penalty_dev)
                    _sync_values = _sync_scalars(
                        *_sync_inputs,
                        backend=backend,
                    )

                    _sync_i = 0
                    _slack_f = _sync_values[_sync_i]
                    _sync_i += 1
                    _trial_obj_f = _sync_values[_sync_i]
                    _sync_i += 1
                    if _trial_need_norm:
                        _trial_coef_norm_f = _sync_values[_sync_i]
                        _sync_i += 1
                    else:
                        _trial_coef_norm_f = 0.0
                    _trial_conv_f = _sync_values[_sync_i]
                    _sync_i += 1
                    if _trial_penalty_dev is not None:
                        _trial_penalty_f = _sync_values[_sync_i]
                    else:
                        _trial_penalty_f = 0.0
                elif _is_gpu and _is_quadratic:
                    # Quadratic smooth penalties also use backtracking, not
                    # the async loop. Piggyback their stopping metrics on the
                    # Armijo synchronization, but retain only accepted trials.
                    (
                        _slack_f,
                        _trial_obj_f,
                        _trial_conv_f,
                        _trial_diff_sq_f,
                    ) = _sync_scalars(
                        slack_dev,
                        q_new_dev,
                        _abs_sum_dev(coef_new - coef_old),
                        _diff_sq_dev,
                        backend=backend,
                    )
                else:
                    _slack_f = _to_float_scalar(slack_dev)

                if _slack_f >= 0:
                    _bt_accepted = True
                    _accepted_diff_sq_dev = _diff_sq_dev
                    if _quantile_gpu_every_iter_check:
                        _accepted_quantile_check = (
                            _trial_obj_f,
                            _trial_coef_norm_f,
                            _trial_conv_f,
                            _trial_need_norm,
                            _trial_penalty_f,
                        )
                    elif _is_gpu and _is_quadratic:
                        _accepted_quadratic_check = (
                            _trial_obj_f,
                            _trial_conv_f,
                            _trial_diff_sq_f,
                        )
                    break
                L *= 1.5
                step = 1.0 / L

            if not _bt_accepted:
                # Never publish an unverified backtracking trial.  Match the
                # maintained Newton-family failure semantics: restore the last
                # accepted iterate, stop, and make the line-search failure
                # visible to the caller.
                coef = _copy_arr(coef_old)
                y_k = _copy_arr(coef_old)
                line_search_failed = True
                break

            coef = coef_new

            # Quadratic backtracking convergence on every backend. Smooth
            # GPU penalties do not enter the async or non-quadratic blocks;
            # without this check even a stationary solution exhausts max_iter.
            # Smooth quadratic objectives require both coefficient-change and
            # proximal-gradient stationarity; non-smooth quadratic objectives
            # retain the objective-stability fallback. Evaluate only the
            # accepted (possibly weighted) trial.
            if _is_quadratic:
                if _accepted_quadratic_check is not None:
                    _obj_val_f, _conv_f, _diff_sq_f = _accepted_quadratic_check
                else:
                    _obj_val_f = float(loss.value(X_proc, y_proc, coef) if sample_weight is None
                                       else loss.fused_value_and_gradient(X_proc, y_proc, coef, sample_weight=_sw_arr)[0])
                    _conv_dev = _abs_sum_dev(coef - coef_old)
                    _conv_f = float(_conv_dev)
                    _diff_sq_f = float(_accepted_diff_sq_dev)
                _obj_val_f += _tracking_penalty_value(penalty, coef)
                if _is_smooth_objective:
                    _pg_norm_f = L * math.sqrt(max(_diff_sq_f, 0.0))
                    if _conv_f < tol and _pg_norm_f < tol:
                        converged = True
                        break
                else:
                    if _conv_f < tol:
                        converged = True
                        break
                    if iteration > 20 and abs(_obj_val_f - _obj_prev_f) < tol * max(abs(_obj_val_f), 1.0):
                        _obj_stable_count += 1
                        if _obj_stable_count >= 5:
                            converged = True
                            break
                    else:
                        _obj_stable_count = 0
                _obj_prev_f = _obj_val_f

            # ═══ GPU: batch ALL checks into ONE sync every _check_interval iterations ═══
            # Skip checks entirely for early iterations (save syncs)
            if _is_gpu and not _is_quadratic:
                # Smooth Quantile already computed coefficient change for the
                # accepted Armijo trial and synchronized it together with the
                # Armijo scalar. Avoid launching the same reduction twice.
                _conv_dev = (
                    None
                    if _accepted_quantile_check is not None
                    else _abs_sum_dev(coef - coef_old)
                )

                # Full check (objective + divergence): every _conv_interval
                _do_full_check = (iteration < 20) or (iteration % _conv_interval == 0)
                # Quick convergence check: every 5 iterations (just convergence metric)
                _do_conv_check = (iteration < 20) or (iteration % 5 == 0)
                # Lipschitz recompute: every 5 iterations (same as CPU)
                _do_lip_check = (iteration > 0 and iteration % 5 == 0)

                if _do_full_check:
                    if _accepted_quantile_check is not None:
                        (
                            _obj_val_f,
                            _coef_norm_f,
                            _conv_f,
                            _need_norm,
                            _precomputed_penalty_f,
                        ) = _accepted_quantile_check
                        _q_new_dev_last = None
                    else:
                        _precomputed_penalty_f = None
                        # Compute ALL check values on device first, then ONE sync
                        _obj_dev = _q_new_dev_last if _q_new_dev_last is not None else (
                            loss.fused_value_and_gradient(X_proc, y_proc, coef, sample_weight=_sw_arr)[0]
                            if sample_weight is not None else loss.value(X_proc, y_proc, coef)
                        )
                        _q_new_dev_last = None

                        # ONE sync: (objective, [coef_norm], coef_change_norm, [diff_sq])
                        _need_norm = (iteration > 10)
                        if _is_smooth_objective:
                            if _need_norm:
                                _obj_val_f, _coef_norm_f, _conv_f, _diff_sq_f = _sync_scalars(
                                    _obj_dev,
                                    _norm2_dev(coef),
                                    _conv_dev,
                                    _accepted_diff_sq_dev,
                                    backend=backend,
                                )
                            else:
                                _obj_val_f, _conv_f, _diff_sq_f = _sync_scalars(
                                    _obj_dev,
                                    _conv_dev,
                                    _accepted_diff_sq_dev,
                                    backend=backend,
                                )
                                _coef_norm_f = 0.0
                        else:
                            if _need_norm:
                                _obj_val_f, _coef_norm_f, _conv_f = _sync_scalars(
                                    _obj_dev, _norm2_dev(coef), _conv_dev, backend=backend
                                )
                            else:
                                _obj_val_f, _conv_f = _sync_scalars(
                                    _obj_dev, _conv_dev, backend=backend
                                )
                                _coef_norm_f = 0.0
                            _diff_sq_f = 0.0

                    _finite_ok = np.isfinite(_obj_val_f)

                    # Finiteness
                    if not _finite_ok:
                        if _coef_best_fista is not None:
                            coef = _copy_arr(_coef_best_fista)
                            y_k = _copy_arr(coef); t_k = 1.0; L *= 2.0
                            continue

                    # Divergence. Smooth Quantile accelerator backtracking
                    # already synchronized its L2 tracking value together with
                    # Armijo/convergence scalars; do not trigger a second
                    # implicit device->host penalty.value() conversion.
                    if _precomputed_penalty_f is None:
                        _precomputed_penalty_f = _tracking_penalty_value(
                            penalty,
                            coef,
                        )
                    _obj_val_f += _precomputed_penalty_f
                    _diverged_f = False
                    if not np.isfinite(_obj_val_f):
                        _diverged_f = True
                    elif _obj_best_fista > 1e-8:
                        _diverged_f = _obj_val_f > _obj_best_fista * 10.0 + 1e-8
                    else:
                        _diverged_f = _obj_val_f > _obj_best_fista + max(abs(_obj_best_fista) * 10.0, 1.0)
                    if not _diverged_f and _need_norm and _coef_norm_f > _DIVERGE_COEF_NORM_CAP:
                        _diverged_f = True
                    if _diverged_f:
                        if _coef_best_fista is not None:
                            coef = _copy_arr(_coef_best_fista)
                        else:
                            coef = _zeros(n_features, backend, ref_tensor=X_proc)
                        y_k = _copy_arr(coef); t_k = 1.0; L *= 2.0
                        continue
                    elif (
                        _obj_val_f <= _obj_best_fista
                        if _is_smooth_objective
                        else _obj_val_f < _obj_best_fista
                    ):
                        _obj_best_fista = _obj_val_f
                        _coef_best_fista = _copy_arr(coef)

                    # Convergence:
                    # Smooth objectives (smooth loss + smooth/no penalty) must
                    # satisfy both iterate stability and proximal-gradient
                    # stationarity L * ||coef - y_k||_2 < tol.  Do not apply
                    # objective-stability early stopping to smooth objectives:
                    # objective differences vanish as O(||coef - coef*||^2),
                    # which aborts FISTA prematurely at O(sqrt(tol)) parameter
                    # and inference error.  Adaptive/non-smooth penalties and
                    # non-smooth losses retain the objective-stability fallback.
                    if _is_smooth_objective:
                        _pg_norm_f = L * math.sqrt(max(_diff_sq_f, 0.0))
                        if _conv_f < tol and _pg_norm_f < tol:
                            if (
                                _coef_best_fista is None
                                or _obj_val_f
                                <= _obj_best_fista
                                + 1e-12 * max(abs(_obj_best_fista), 1.0)
                            ):
                                _obj_best_fista = min(_obj_best_fista, _obj_val_f)
                                _coef_best_fista = _copy_arr(coef)
                            converged = True
                            break
                    else:
                        if _conv_f < tol:
                            converged = True
                            break
                        if iteration > 20 and abs(_obj_val_f - _obj_prev_f) < tol * max(abs(_obj_val_f), 1.0):
                            _obj_stable_count += 1
                            if _obj_stable_count >= 5:
                                converged = True
                                break
                        else:
                            _obj_stable_count = 0
                    _obj_prev_f = _obj_val_f

                    # Periodic Lipschitz recompute
                    if _do_lip_check:
                        _relative_change = _conv_f / max(_coef_norm_f, 1e-10) if _need_norm else 1.0
                        if _relative_change > 1e-3:
                            L_new = _call_with_weight(loss.lipschitz, X_proc, coef, y=y_proc, sample_weight=_sw_arr)
                            _lip_safety_recomp = getattr(loss, '_lipschitz_safety', 1.0)
                            if _lip_safety_recomp > 1.0:
                                L_new *= _lip_safety_recomp
                            if _smooth_lip > 0:
                                L_new += _smooth_lip
                            L = max(L, L_new) if L_new > L else max(L * 0.8, L_new)

                # Quick convergence check (just sync convergence metric)
                elif _do_conv_check:
                    if _is_smooth_objective:
                        _conv_f, _diff_sq_f = _sync_scalars(
                            _conv_dev, _accepted_diff_sq_dev, backend=backend
                        )
                        _pg_norm_f = L * math.sqrt(max(_diff_sq_f, 0.0))
                        if _conv_f < tol and _pg_norm_f < tol:
                            _final_obj_dev = (
                                _q_new_dev_last
                                if _q_new_dev_last is not None
                                else (
                                    loss.fused_value_and_gradient(
                                        X_proc,
                                        y_proc,
                                        coef,
                                        sample_weight=_sw_arr,
                                    )[0]
                                    if sample_weight is not None
                                    else loss.value(X_proc, y_proc, coef)
                                )
                            )
                            _final_obj_f = _to_float_scalar(
                                _final_obj_dev
                            ) + _tracking_penalty_value(penalty, coef)
                            if not np.isfinite(_final_obj_f):
                                if _coef_best_fista is not None:
                                    coef = _copy_arr(_coef_best_fista)
                                y_k = _copy_arr(coef); t_k = 1.0; L *= 2.0
                                continue
                            if (
                                _coef_best_fista is None
                                or _final_obj_f
                                <= _obj_best_fista
                                + 1e-12 * max(abs(_obj_best_fista), 1.0)
                            ):
                                _obj_best_fista = min(
                                    _obj_best_fista, _final_obj_f
                                )
                                _coef_best_fista = _copy_arr(coef)
                            converged = True
                            break
                    else:
                        _conv_f = _to_float_scalar(_conv_dev)
                        if _conv_f < tol:
                            converged = True
                            break

                    # Lipschitz recompute (reuse convergence sync)
                    if _do_lip_check:
                        _coef_norm_f = _to_float_scalar(_norm2_dev(coef))
                        _relative_change = _conv_f / max(_coef_norm_f, 1e-10)
                        if _relative_change > 1e-3:
                            L_new = _call_with_weight(loss.lipschitz, X_proc, coef, y=y_proc, sample_weight=_sw_arr)
                            _lip_s = getattr(loss, '_lipschitz_safety', 1.0)
                            if _lip_s > 1.0: L_new *= _lip_s
                            if _smooth_lip > 0: L_new += _smooth_lip
                            L = max(L, L_new) if L_new > L else max(L * 0.8, L_new)

            elif not _is_quadratic:
                # CPU path: check every iteration
                if _q_new_dev_last is not None:
                    _obj_dev = _q_new_dev_last; _q_new_dev_last = None
                else:
                    _obj_dev = loss.value(X_proc, y_proc, coef) if sample_weight is None else \
                        loss.fused_value_and_gradient(X_proc, y_proc, coef, sample_weight=_sw_arr)[0]
                _obj_val_f = float(_obj_dev) + _tracking_penalty_value(penalty, coef)
                _conv_dev = _abs_sum_dev(coef - coef_old)
                _conv_f = float(_conv_dev)

                if not np.isfinite(_obj_val_f):
                    if _coef_best_fista is not None:
                        coef = _copy_arr(_coef_best_fista)
                    y_k = _copy_arr(coef); t_k = 1.0; L *= 2.0; continue

                _diverged_f = False
                if _obj_best_fista > 1e-8:
                    _diverged_f = _obj_val_f > _obj_best_fista * 10.0 + 1e-8
                else:
                    _diverged_f = _obj_val_f > _obj_best_fista + max(abs(_obj_best_fista) * 10.0, 1.0)
                if _diverged_f:
                    if _coef_best_fista is not None:
                        coef = _copy_arr(_coef_best_fista)
                    else:
                        coef = _zeros(n_features, backend, ref_tensor=X_proc)
                    y_k = _copy_arr(coef); t_k = 1.0; L *= 2.0; continue
                elif (
                    _obj_val_f <= _obj_best_fista
                    if _is_smooth_objective
                    else _obj_val_f < _obj_best_fista
                ):
                    _obj_best_fista = _obj_val_f
                    _coef_best_fista = _copy_arr(coef)

                # Convergence: smooth objectives require iterate stability plus
                # proximal-gradient stationarity (no premature objective-change
                # stop); non-smooth objectives retain the stability fallback.
                if _is_smooth_objective:
                    _pg_norm_f = L * math.sqrt(max(float(_accepted_diff_sq_dev), 0.0))
                    if _conv_f < tol and _pg_norm_f < tol:
                        if (
                            _coef_best_fista is None
                            or _obj_val_f
                            <= _obj_best_fista
                            + 1e-12 * max(abs(_obj_best_fista), 1.0)
                        ):
                            _obj_best_fista = min(_obj_best_fista, _obj_val_f)
                            _coef_best_fista = _copy_arr(coef)
                        converged = True
                        break
                else:
                    if _conv_f < tol:
                        converged = True
                        break
                    if iteration > 20 and abs(_obj_val_f - _obj_prev_f) < tol * max(abs(_obj_val_f), 1.0):
                        _obj_stable_count += 1
                        if _obj_stable_count >= 5:
                            converged = True
                            break
                    else:
                        _obj_stable_count = 0
                _obj_prev_f = _obj_val_f

                # Lipschitz recompute
                if iteration > 0 and iteration % 5 == 0:
                    _coef_change_f = float(_abs_sum_dev(coef - coef_old))
                    _coef_norm_f = float(_norm2_dev(coef))
                    if _coef_change_f / max(_coef_norm_f, 1e-10) > 1e-3:
                        L_new = _call_with_weight(loss.lipschitz, X_proc, coef, y=y_proc, sample_weight=_sw_arr)
                        _lip_s = getattr(loss, '_lipschitz_safety', 1.0)
                        if _lip_s > 1.0: L_new *= _lip_s
                        if _smooth_lip > 0: L_new += _smooth_lip
                        L = max(L, L_new) if L_new > L else max(L * 0.8, L_new)

        # Momentum update -- all backends
        if _skip_momentum:
            # No momentum (e.g. inverse_gaussian): just copy coef
            y_k = _copy_arr(coef)
        elif _effective_momentum_beta_cap is not None:
            # Conservative momentum with capped beta. Quantile's async
            # non-smooth cv_mode path uses the same 0.5 cap as the dedicated
            # sparse-CV FISTA engine.
            y_k, t_k = _nesterov_update(
                coef,
                coef_old,
                t_k,
                beta_cap=_effective_momentum_beta_cap,
            )
        else:
            y_k, t_k = _nesterov_update(coef, coef_old, t_k)

        # Note: convergence check is now inside the batched sync above (GPU)
        # or inside the CPU path (CPU). No duplicate check needed.

    # Return best iterate if available
    if _coef_best_fista is not None:
        coef = _copy_arr(_coef_best_fista)

    n_iter = iteration + 1
    warning_stacklevel = (
        _external_warning_stacklevel()
        if str(getattr(loss, "name", "") or "").lower() == "quantile"
        else 2
    )
    if line_search_failed:
        warnings.warn(
            "fista_solver line search failed to find an acceptable proximal "
            f"step (loss={getattr(loss, 'name', '?')}, "
            f"penalty={getattr(penalty, 'name', '?')}); returning an "
            "accepted iterate (the tracked best accepted iterate when available).",
            ConvergenceWarning,
            stacklevel=warning_stacklevel,
        )
    elif not converged:
        loss_name = str(getattr(loss, "name", "") or "").lower()
        _async_diagnostics = ""
        if _quantile_async_nonsmooth:
            _async_diagnostics = (
                " Async diagnostics:"
                f" last_checked_objective={_quantile_async_last_obj!r},"
                f" last_checked_delta={_quantile_async_last_delta!r},"
                f" last_step={_quantile_async_last_step!r},"
                " step_contractions="
                f"{_quantile_async_step_contractions}."
            )
        if loss_name == "quantile":
            advice = (
                "Increase max_iter or relax tol if appropriate. "
                "For Quantile L2/no-penalty objectives, IRLS is also supported; "
                "for nonsmooth penalties use a Quantile-compatible proximal route."
            )
        else:
            advice = (
                "Consider increasing max_iter or using a different solver "
                "(newton, lbfgs, irls)."
            )
        warnings.warn(
            f"fista_solver did not converge within {max_iter} iterations "
            f"(loss={getattr(loss, 'name', '?')}, penalty={getattr(penalty, 'name', '?')}). "
            + advice
            + _async_diagnostics,
            ConvergenceWarning,
            stacklevel=warning_stacklevel,
        )
    return coef, n_iter
