"""
ElasticNetCV: Cross-validated Elastic Net regression with GPU support.
"""

__all__ = ["ElasticNetCV"]

from typing import Any, Dict, List, Optional, Tuple, Union
from collections import OrderedDict
import hashlib
import numpy as np

from statgpu._config import Device, cuda_available
from statgpu.cross_validation._base import CVEstimatorBase, batch_mse as _batch_mse_cv
from statgpu.backends import get_backend
from statgpu.linear_model.wrappers._elasticnet import ElasticNet
from ._device import (
    cv_refit_device,
    resolve_cv_backend,
    validate_cv_sample_weight,
)


# =============================================================================
# CV Cache
# =============================================================================

import threading

_ELASTICNET_CV_CACHE_MAXSIZE = int(64)
_ELASTICNET_CV_CACHE: "OrderedDict[Tuple[Any, ...], Dict[str, Any]]" = OrderedDict()
_ELASTICNET_CV_CACHE_LOCK = threading.Lock()


def _elasticnet_cv_cache_get(cache_key: Optional[Tuple[Any, ...]]) -> Optional[Dict[str, Any]]:
    """Get cached ElasticNet CV results."""
    if cache_key is None:
        return None
    with _ELASTICNET_CV_CACHE_LOCK:
        val = _ELASTICNET_CV_CACHE.get(cache_key)
        if val is not None:
            _ELASTICNET_CV_CACHE.move_to_end(cache_key)
        return val


def _elasticnet_cv_cache_put(cache_key: Optional[Tuple[Any, ...]], value: Dict[str, Any]) -> None:
    """Put cached ElasticNet CV results."""
    if cache_key is None:
        return
    with _ELASTICNET_CV_CACHE_LOCK:
        _ELASTICNET_CV_CACHE[cache_key] = value
        _ELASTICNET_CV_CACHE.move_to_end(cache_key)
        while len(_ELASTICNET_CV_CACHE) > _ELASTICNET_CV_CACHE_MAXSIZE:
            _ELASTICNET_CV_CACHE.popitem(last=False)


def _make_elasticnet_cv_auto_cache_key(
    X_shape: Tuple[int, ...],
    y_shape: Tuple[int, ...],
    l1_ratios: Tuple[float, ...],
    alphas: Optional[np.ndarray],
    n_alphas: int,
    alpha_min_ratio: float,
    folds: List[Tuple[np.ndarray, np.ndarray]],
    fit_intercept: bool,
    use_gpu: bool,
    max_iter: int,
    tol: float,
    sample_weight_shape: Optional[Tuple[int, ...]] = None,
    data_digest: Optional[bytes] = None,
) -> Tuple[Any, ...]:
    """Generate automatic cache key for ElasticNet CV."""
    h = hashlib.blake2b(digest_size=32)
    h.update(np.asarray(X_shape, dtype=np.int64).tobytes())
    h.update(np.asarray(y_shape, dtype=np.int64).tobytes())
    if data_digest is not None:
        h.update(data_digest)
    h.update(np.asarray(l1_ratios, dtype=np.float64).tobytes())
    if alphas is not None:
        h.update(np.asarray(alphas, dtype=np.float64).tobytes())
    h.update(str(n_alphas).encode("utf-8"))
    h.update(str(alpha_min_ratio).encode("utf-8"))
    h.update(str(fit_intercept).encode("utf-8"))
    h.update(str(use_gpu).encode("utf-8"))
    h.update(str(max_iter).encode("utf-8"))
    h.update(str(tol).encode("utf-8"))
    h.update(str(len(folds)).encode("utf-8"))
    for train_idx, test_idx in folds:
        train_idx_arr = (
            train_idx
            if isinstance(train_idx, np.ndarray) and train_idx.dtype == np.int64
            else np.asarray(train_idx, dtype=np.int64)
        )
        test_idx_arr = (
            test_idx
            if isinstance(test_idx, np.ndarray) and test_idx.dtype == np.int64
            else np.asarray(test_idx, dtype=np.int64)
        )
        h.update(train_idx_arr.tobytes())
        h.update(test_idx_arr.tobytes())
    if sample_weight_shape is not None:
        h.update(np.asarray(sample_weight_shape, dtype=np.int64).tobytes())
    return h.hexdigest()


from statgpu.cross_validation._base import hash_cv_data as _hash_data


# =============================================================================
# K-fold helpers
# =============================================================================

from statgpu.cross_validation._base import kfold_indices as _kfold_indices, folds_are_complete as _folds_are_complete


# =============================================================================
# Alpha grid generation for ElasticNet
# =============================================================================


def _default_elasticnet_alpha_grid(
    X,
    y,
    l1_ratio: float = 0.5,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-3,
    sample_weight=None,
) -> np.ndarray:
    """Generate a grid for the declared weighted ElasticNet objective."""
    X_arr = np.asarray(X, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64).reshape(-1)
    if sample_weight is None:
        weight = np.ones(y_arr.shape[0], dtype=np.float64)
    else:
        weight = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
    weight_sum = float(np.sum(weight))
    X_mean = np.sum(X_arr * weight[:, None], axis=0) / weight_sum
    y_mean = float(np.sum(y_arr * weight) / weight_sum)
    X_centered = X_arr - X_mean
    y_centered = y_arr - y_mean
    Xty = X_centered.T @ (weight * y_centered)
    l1r = max(float(l1_ratio), 1e-6)
    alpha_max = float(np.max(np.abs(Xty))) / (weight_sum * l1r)
    alpha_max = max(alpha_max, 1e-6)
    if int(n_alphas) <= 1:
        return np.asarray([alpha_max], dtype=np.float64)
    alpha_min = max(float(alpha_min_ratio) * alpha_max, 1e-6)
    return np.geomspace(alpha_max, alpha_min, num=int(n_alphas)).astype(np.float64)


def _default_elasticnet_alpha_grid_backend(
    X,
    y,
    backend,
    l1_ratio: float = 0.5,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-3,
    sample_weight=None,
) -> np.ndarray:
    """Backend-native weighted ElasticNet alpha grid."""
    X_arr = backend.asarray(X, dtype=backend.float64)
    y_arr = backend.asarray(y, dtype=backend.float64).reshape(-1)
    if sample_weight is None:
        weight = backend.ones(y_arr.shape[0], dtype=backend.float64)
    else:
        weight = backend.asarray(sample_weight, dtype=backend.float64).reshape(-1)
    weight_sum = float(backend.sum(weight))
    X_mean = backend.sum(X_arr * weight[:, None], axis=0) / weight_sum
    y_mean = backend.sum(y_arr * weight) / weight_sum
    X_centered = X_arr - X_mean
    y_centered = y_arr - y_mean
    Xty = X_centered.T @ (weight * y_centered)
    l1r = max(float(l1_ratio), 1e-6)
    alpha_max = float(backend.max(backend.abs(Xty))) / (weight_sum * l1r)
    alpha_max = max(alpha_max, 1e-6)
    if int(n_alphas) <= 1:
        return np.asarray([alpha_max], dtype=np.float64)
    alpha_min = max(float(alpha_min_ratio) * alpha_max, 1e-6)
    return np.geomspace(alpha_max, alpha_min, num=int(n_alphas)).astype(np.float64)

# =============================================================================
# CV main function
# =============================================================================

def _select_elasticnet_params_cv(
    X,
    y,
    *,
    l1_ratios=None,
    alphas=None,
    n_alphas: int = 100,
    alpha_min_ratio: float = 1e-3,
    cv_folds: int = 5,
    cv_splits=None,
    random_state: Optional[int] = None,
    sample_weight=None,
    fit_intercept: bool = True,
    device: Union[str, Device] = Device.CPU,
    max_iter: int = 1000,
    tol: float = 1e-4,
    return_details: bool = False,
    cache_key: Optional[Tuple[Any, ...]] = None,
):
    """
    Select alpha and l1_ratio for Elastic Net via K-fold cross-validation.

    Parameters
    ----------
    X : array-like
        Design matrix (n_samples, n_features).
    y : array-like
        Response vector.
    l1_ratios : array-like or None
        L1 ratios to try. If None, uses [0.2, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99].
    alphas : array-like or None
        Alpha values to try. If None, generates n_alphas values.
    n_alphas : int
        Number of alpha values (if alphas is None).
    alpha_min_ratio : float
        Minimum alpha ratio.
    cv_folds : int
        Number of CV folds.
    cv_splits : list or None
        Pre-computed CV splits.
    random_state : int or None
        Random seed.
    sample_weight : array-like or None
        Sample weights.
    fit_intercept : bool
        Whether to fit intercept.
    device : str or Device
        Device to use.
    max_iter : int
        Maximum iterations.
    tol : float
        Convergence tolerance.
    return_details : bool
        Whether to return full CV details.
    cache_key : tuple or None
        Cache key.

    Returns
    -------
    best_alpha : float
    best_l1_ratio : float
    details : dict (if return_details=True)
    """
    (
        device_name,
        backend_name,
        backend,
        use_gpu,
        gpu_input_cupy,
        gpu_input_torch,
    ) = resolve_cv_backend(device, X)
    gpu_requested = use_gpu

    # Validate inputs
    X_np = None
    y_np = None
    sample_weight_np = None

    if gpu_input_cupy or gpu_input_torch:
        if len(tuple(X.shape)) != 2:
            raise ValueError("X must be a 2D array")
        n_samples = int(X.shape[0])
        # backend was selected strictly by resolve_cv_backend above
        y_check = backend.asarray(y).reshape(-1)
        if int(y_check.shape[0]) != n_samples:
            raise ValueError("y must have the same number of rows as X")
    else:
        X_np = np.asarray(X, dtype=np.float64)
        y_np = np.asarray(y, dtype=np.float64).reshape(-1)
        if sample_weight is not None:
            sample_weight_np = np.asarray(sample_weight, dtype=np.float64).reshape(-1)
        if X_np.ndim != 2:
            raise ValueError("X must be a 2D array")
        if y_np.shape[0] != X_np.shape[0]:
            raise ValueError("y must have the same number of rows as X")
        n_samples = int(X_np.shape[0])

    validated_weight = validate_cv_sample_weight(sample_weight, n_samples)
    if validated_weight is not None and not use_gpu:
        sample_weight_np = np.asarray(validated_weight, dtype=np.float64).reshape(-1)

    # Default l1_ratios
    if l1_ratios is None:
        l1_ratios_arr = np.asarray([0.2, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99], dtype=np.float64)
    else:
        l1_ratios_arr = np.asarray(l1_ratios, dtype=np.float64)
        l1_ratios_arr = l1_ratios_arr[(l1_ratios_arr >= 0.0) & (l1_ratios_arr <= 1.0)]

    if l1_ratios_arr.size == 0:
        l1_ratios_arr = np.asarray([0.5], dtype=np.float64)

    n_l1_ratios = int(l1_ratios_arr.size)

    # Generate alpha grids for each l1_ratio (use integer index as key)
    alpha_grids = {}
    for l1_idx, l1r in enumerate(l1_ratios_arr):
        if alphas is None:
            if gpu_input_cupy or gpu_input_torch:
                # backend was selected strictly by resolve_cv_backend above
                alpha_grids[l1_idx] = _default_elasticnet_alpha_grid_backend(
                    X, y, backend, l1_ratio=l1r, n_alphas=n_alphas,
                    alpha_min_ratio=alpha_min_ratio, sample_weight=validated_weight,
                )
            else:
                alpha_grids[l1_idx] = _default_elasticnet_alpha_grid(
                    X_np, y_np, l1_ratio=l1r, n_alphas=n_alphas,
                    alpha_min_ratio=alpha_min_ratio, sample_weight=sample_weight_np,
                )
        else:
            alpha_grid = np.asarray(alphas, dtype=np.float64)
            alpha_grid = alpha_grid[np.isfinite(alpha_grid)]
            alpha_grid = alpha_grid[alpha_grid > 0.0]
            if alpha_grid.size == 0:
                if gpu_input_cupy or gpu_input_torch:
                    # backend was selected strictly by resolve_cv_backend above
                    alpha_grids[l1_idx] = _default_elasticnet_alpha_grid_backend(
                        X, y, backend, l1_ratio=l1r, n_alphas=n_alphas,
                        alpha_min_ratio=alpha_min_ratio, sample_weight=validated_weight,
                    )
                else:
                    alpha_grids[l1_idx] = _default_elasticnet_alpha_grid(
                        X_np, y_np, l1_ratio=l1r, n_alphas=n_alphas,
                        alpha_min_ratio=alpha_min_ratio, sample_weight=sample_weight_np,
                    )
            else:
                alpha_grids[l1_idx] = alpha_grid

    # Handle degenerate cases
    if int(n_samples) < 4 or int(cv_folds) < 2:
        # Use first l1_ratio and first alpha
        l1r0 = float(l1_ratios_arr[0])
        alpha0 = float(alpha_grids[0][0])
        if not return_details:
            return alpha0, l1r0
        details = {
            "alpha": alpha0,
            "l1_ratio": l1r0,
            "alphas": alpha_grids[0].astype(np.float64),
            "l1_ratios": l1_ratios_arr.astype(np.float64),
            "mse_path": np.full((int(n_l1_ratios), int(alpha_grids[0].size), 1), np.nan, dtype=np.float64),
            "mean_mse": np.full((int(n_l1_ratios), int(alpha_grids[0].size)), np.nan, dtype=np.float64),
        }
        return alpha0, l1r0, details

    # Generate CV folds
    if cv_splits is not None:
        from statgpu.linear_model.wrappers._lasso import _normalize_cv_splits
        folds = _normalize_cv_splits(cv_splits, n_samples=int(n_samples))
    else:
        folds = _kfold_indices(n_samples=int(n_samples), n_splits=int(cv_folds), random_state=random_state)

    n_folds = int(len(folds))

    # Auto-cache disabled by default to prevent stale results across datasets.
    cache_key_eff = cache_key

    cached_result = _elasticnet_cv_cache_get(cache_key_eff)
    if cached_result is not None:
        if return_details:
            return cached_result["alpha"], cached_result["l1_ratio"], cached_result
        return cached_result["alpha"], cached_result["l1_ratio"]

    # Initialize MSE storage
    # mse_path: (n_l1_ratios, n_alphas, n_folds)
    max_n_alphas = max(len(ag) for ag in alpha_grids.values())
    mse_path = np.full((n_l1_ratios, max_n_alphas, n_folds), np.nan, dtype=np.float64)

    # backend was selected strictly by resolve_cv_backend above

    xp = backend.xp

    # Check if we should use warm-start path optimization
    # Warm-start works when: CPU backend, no sample_weight, fit_intercept handled by centering
    use_warm_start = (
        backend.name == 'numpy'
        and not use_gpu
        and sample_weight_np is None
    )

    # Precompute per-fold data and XtX (independent of l1_ratio)
    fold_data = []  # (X_train, y_train, X_val, y_val, sw_train, sw_val)
    fold_xtx = []   # (XtX_fold, L_fold) for warm-start path

    for fold_idx, (train_idx, val_idx) in enumerate(folds):
        train_idx_arr = backend.asarray(train_idx)
        val_idx_arr = backend.asarray(val_idx)

        # Split data
        if gpu_input_cupy or gpu_input_torch:
            X_train_raw = X[train_idx_arr]
            y_train_raw = y[train_idx_arr]
            X_val = X[val_idx_arr]
            y_val = y[val_idx_arr]
            if sample_weight is not None:
                sw_train = sample_weight[train_idx_arr]
                sw_val = sample_weight[val_idx_arr]
            else:
                sw_train = None
                sw_val = None
            X_train = X_train_raw
            y_train = y_train_raw
        else:
            X_train_np = X_np[train_idx]
            y_train_np = y_np[train_idx]
            X_val = backend.asarray(X_np[val_idx])
            y_val = backend.asarray(y_np[val_idx])
            if sample_weight_np is not None:
                sw_train = backend.asarray(sample_weight_np[train_idx])
                sw_val = backend.asarray(sample_weight_np[val_idx])
            else:
                sw_train = None
                sw_val = None
            X_train = X_train_np
            y_train = y_train_np

        fold_data.append((X_train, y_train, X_val, y_val, sw_train, sw_val))

        # Precompute XtX and Lipschitz for warm-start path (independent of l1_ratio)
        if use_warm_start:
            if fit_intercept:
                X_mean_fold = np.mean(X_train_np, axis=0)
                y_mean_fold = np.mean(y_train_np)
                Xc = X_train_np - X_mean_fold
                yc = y_train_np - y_mean_fold
            else:
                Xc = X_train_np
                yc = y_train_np

            XtX_fold = Xc.T @ Xc
            eig_max = np.linalg.eigvalsh(XtX_fold)[-1]
            L_fold = float(eig_max / len(train_idx))
            fold_xtx.append((XtX_fold, L_fold))
        else:
            fold_xtx.append(None)

    # CV loop: iterate over l1_ratio and folds
    for l1_idx, l1_ratio in enumerate(l1_ratios_arr):
        alpha_grid = alpha_grids[l1_idx]
        n_alphas_this = len(alpha_grid)

        for fold_idx, (train_idx, val_idx) in enumerate(folds):
            X_train, y_train, X_val, y_val, sw_train, sw_val = fold_data[fold_idx]

            # For CPU warm-start path: precompute per-fold data to avoid redundant work
            if use_warm_start:
                # The alpha grid should be sorted descending for warm-start to work well
                # (largest alpha first -> sparsest solution -> warm-start to smaller alpha)
                alpha_grid_sorted = np.sort(alpha_grid)[::-1]
                sort_indices = np.argsort(alpha_grid)[::-1]

                # Sort alpha_grid for warm-start path
                alpha_grid_ws = alpha_grid_sorted

                # Reuse precomputed XtX and Lipschitz
                XtX_fold, L_fold = fold_xtx[fold_idx]

                # Fit alphas with warm-start (descending order)
                prev_coef = None
                for alpha_idx_ws, alpha in enumerate(alpha_grid_ws):
                    orig_idx = sort_indices[alpha_idx_ws]

                    # Create model with known L to avoid recomputation
                    model = ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=max_iter,
                        tol=tol,
                        fit_intercept=fit_intercept,
                        device='cpu',
                        lipschitz_L=(
                            L_fold
                            if np.isfinite(L_fold) and L_fold > 0.0
                            else None
                        ),
                    )

                    model.fit(X_train, y_train, initial_coef=prev_coef)

                    # Store result
                    mse_val = _batch_mse_cv(
                        X_val, y_val,
                        model.coef_.reshape(1, -1),
                        np.array([model.intercept_]),
                    )
                    mse_path[l1_idx, orig_idx, fold_idx] = float(mse_val[0])
                    prev_coef = model.coef_.copy()
            else:
                # Original approach for GPU or with sample weights
                for alpha_idx, alpha in enumerate(alpha_grid):
                    # Convert backend to device string that ElasticNet understands
                    if backend.name == 'numpy':
                        enet_device = 'cpu'
                    elif backend.name == 'cupy':
                        enet_device = 'cuda'
                    elif backend.name == 'torch':
                        enet_device = 'torch'
                    else:
                        enet_device = 'cpu'

                    model = ElasticNet(
                        alpha=alpha,
                        l1_ratio=l1_ratio,
                        max_iter=max_iter,
                        tol=tol,
                        fit_intercept=fit_intercept,
                        device=enet_device,
                    )
                    model.fit(X_train, y_train, sample_weight=sw_train)

                    # Compute validation MSE
                    mse_val = _batch_mse_cv(
                        X_val, y_val,
                        model.coef_.reshape(1, -1),
                        np.array([model.intercept_]),
                        sample_weight=sw_val,
                    )

                    mse_path[l1_idx, alpha_idx, fold_idx] = float(mse_val[0])

    # Compute mean and std MSE across folds
    mean_mse = np.nanmean(mse_path, axis=2)  # (n_l1_ratios, n_alphas)
    std_mse = np.nanstd(mse_path, axis=2)

    # Find best (l1_ratio, alpha) combination
    best_l1_idx, best_alpha_idx = np.unravel_index(np.nanargmin(mean_mse), mean_mse.shape)

    best_l1_ratio = float(l1_ratios_arr[best_l1_idx])
    best_alpha_grid = alpha_grids[best_l1_idx]
    best_alpha = float(best_alpha_grid[best_alpha_idx])
    best_mse = float(mean_mse[best_l1_idx, best_alpha_idx])

    # Prepare details
    details = {
        "alpha": best_alpha,
        "l1_ratio": best_l1_ratio,
        "alphas": alpha_grids,
        "l1_ratios": l1_ratios_arr.astype(np.float64),
        "mse_path": mse_path.astype(np.float64),
        "mean_mse": mean_mse.astype(np.float64),
        "std_mse": std_mse.astype(np.float64),
        "best_mse": best_mse,
        "n_folds": n_folds,
    }

    # Cache result
    if _ELASTICNET_CV_CACHE_MAXSIZE > 0:
        _elasticnet_cv_cache_put(cache_key_eff, details)

    if return_details:
        return best_alpha, best_l1_ratio, details

    return best_alpha, best_l1_ratio


# =============================================================================
# ElasticNetCV Class
# =============================================================================

class ElasticNetCV(CVEstimatorBase):
    """
    Cross-validated Elastic Net regression with GPU support.

    Elastic Net combines L1 (Lasso) and L2 (Ridge) regularization:

        minimize (1/(2n)) * ||y - Xw||²₂ + α * l1_ratio * ||w||₁ + 0.5 * α * (1 - l1_ratio) * ||w||²₂

    This class selects alpha and l1_ratio by minimum mean validation MSE over
    the candidate grid, then refits on all supplied training rows. The displayed
    objective omits the optional unpenalized intercept; analytic weights replace
    the average squared loss with sum(w * residual**2) / (2 * sum(w)).

    Parameters
    ----------
    l1_ratio : float or array-like, default=0.5
        L1 regularization ratio. 0.0 = Ridge, 1.0 = Lasso.
        If array-like, CV is performed over all valid values. Supply explicit
        alphas for zero or near-zero ratios; the automatic L1-based grid can
        otherwise contain only excessively large Ridge penalties.
    alphas : array-like or None, default=None
        Positive finite alpha values to try. If None, generates n_alphas values
        separately for each ratio. The automatic rule divides a weighted-average centered X/y
        cross-product by max(l1_ratio, 1e-6), and centers even when
        fit_intercept=False. Use an explicit grid for no-intercept fits too.
    n_alphas : int, default=100
        Number of alpha values (if alphas is None).
    alpha_min_ratio : float, default=1e-3
        Minimum alpha as a ratio of max alpha.
    cv : int, default=5
        Number of CV folds.
    cv_splits : iterable of index pairs or None, default=None
        Explicit (training, validation) row indices override shuffled K-fold.
        Use a reusable list and construct grouped/time-aware splits explicitly.
    fit_intercept : bool, default=True
        Whether to fit intercept.
    max_iter : int, default=1000
        Maximum iterations for solver.
    tol : float, default=1e-4
        Convergence tolerance.
    device : str or Device, default=Device.AUTO
        Computation device: 'cpu', 'cuda' (CuPy), 'torch' (Torch CUDA), or 'auto'.
    compute_inference : bool, default=False
        Compute debiased inference on the final full-data ``estimator_`` only,
        conditional on selected tuning; no inference-method selector is exposed.
    nodewise_alpha : float or None, keyword-only, default=None
        Positive node-wise precision tuning for final debiased inference;
        does not change the CV grid, losses, or prediction coefficients.
    random_state : int or None, default=None
        Random seed for CV splits.
    n_jobs : int or None, default=None
        Number of parallel jobs (not yet implemented).

    Attributes
    ----------
    alpha_ : float
        Selected alpha value.
    l1_ratio_ : float
        Selected l1_ratio value.
    coef_ : ndarray
        Coefficients of the final model.
    intercept_ : float
        Intercept of the final model.
    cv_results_ : dict
        With r ratios, a maximum alpha count and f folds: mse_path (r, a, f),
        mean_mse/std_mse (r, a), alphas mapping ratio indices to actual grids,
        l1_ratios (r,), and scalar best_alpha/best_l1_ratio. Larger ratios can
        have a different alpha grid; use the stored mapping to label results.
    best_score_ : float
        Negative minimum mean validation MSE across CV folds (larger is better).

    estimator_ : ElasticNet
        Final full-data estimator. Read enabled coefficient inference here.
    n_iter_ : int
        Final-fit iteration count, not a convergence certificate.
    cv_selected_device_ : str or Device
        Device selected for the final fit.
    nodewise_alpha_ : float or None
        Final estimator's resolved node-wise inference penalty, when available.

    Methods
    -------
    fit(X, y, sample_weight=None)
        Return self; finite X (n, p), one-dimensional y (n,), optional finite
        nonnegative analytic weights (n,) with positive total. No formula API.
    predict(X)
        NumPy predictions (m,), through the final estimator's default behavior.
    score(X, y)
        Unweighted held-out R-squared, not the negative MSE used for selection.
        No evaluation-weight argument; use estimator_.score for validated weights.
    summary()
        Print the final estimator's inference report and return None. Requires
        successful enabled inference on the final refit.
    get_params(deep=True), set_params(**params)
        Read/update configuration; a nonempty valid update clears fitted state.
    adjust_pvalues, combine_pvalues, bootstrap_statistic, permutation_test
        Shared estimator helpers for supplied data/p-values; they do not rerun CV.

    Notes
    -----
    Generated folds are shuffled K-fold, not stratified, grouped or time-aware.
    For custom splits use a reusable list of nonempty, disjoint integer index
    pairs without repeated rows. Validate them yourself: the shared splitter
    currently casts/reshapes indices and accepts overlaps. Each weighted fold
    needs positive weight mass. Learn preprocessing within each training fold,
    using an external loop when necessary; no scoring callable is accepted here.
    The current path below four rows does not return usable CV results.
    Invalid grid entries are filtered, and an empty valid grid falls back to
    automatic generation. Invalid ratios are filtered, defaulting to 0.5 if all
    are removed; validate the intended scientific search yourself.
    Inference conditions on selected alpha/l1_ratio and does not account for
    tuning uncertainty. There is no solver, stopping, cov_type or inference_method
    constructor control. Training weights do not automatically weight score().

    Examples
    --------
    >>> import numpy as np
    >>> from statgpu.linear_model import ElasticNetCV
    >>> rng = np.random.default_rng(19)
    >>> X = rng.normal(size=(160, 3))
    >>> y = 1 + X @ np.array([1.0, -0.5, 0.0]) + rng.normal(scale=0.4, size=160)
    >>> model = ElasticNetCV(l1_ratio=[0.3, 0.7], alphas=[0.03, 0.1],
    ...                      cv=3, random_state=7, device="cpu")
    >>> _ = model.fit(X[:120], y[:120])
    >>> model.predict(X[120:]).shape
    (40,)
    >>> bool(np.isclose(model.best_score_, -np.min(model.cv_results_["mean_mse"])))
    True
    """

    def __init__(
        self,
        l1_ratio=0.5,
        *,
        alphas=None,
        n_alphas: int = 100,
        alpha_min_ratio: float = 1e-3,
        cv: int = 5,
        cv_splits=None,
        fit_intercept: bool = True,
        device: Union[str, Device] = Device.AUTO,
        n_jobs: Optional[int] = None,
        compute_inference: bool = False,
        max_iter: int = 1000,
        tol: float = 1e-4,
        random_state: Optional[int] = None,
    ):
        super().__init__(
            cv=cv,
            random_state=random_state,
            device=device,
            n_jobs=n_jobs,
        )
        self.l1_ratio = l1_ratio
        self.alphas = alphas
        self.n_alphas = int(n_alphas)
        self.alpha_min_ratio = float(alpha_min_ratio)
        self.cv = int(cv)
        self.cv_splits = cv_splits
        self.fit_intercept = bool(fit_intercept)
        self.compute_inference = bool(compute_inference)
        self.max_iter = int(max_iter)
        self.tol = float(tol)

        # Output attributes
        self.alpha_ = None
        self.l1_ratio_ = None
        self.coef_ = None
        self.intercept_ = None
        self.cv_results_ = None
        self.best_score_ = None
        self.n_iter_ = None
        self.estimator_ = None
        self.cv_selected_device_ = None

    def _reset_cv_fit_state(self):
        """Clear all fitted outputs before a new CV attempt."""
        self._fitted = False
        self.alpha_ = None
        self.l1_ratio_ = None
        self.coef_ = None
        self.intercept_ = None
        self.cv_results_ = None
        self.best_score_ = None
        self.n_iter_ = None
        self.estimator_ = None
        self.cv_selected_device_ = None

    def _fit_cv(self, X, y, sample_weight=None):
        """
        Fit Elastic Net with K-fold cross-validation.

        Parameters
        ----------
        X : array-like
            Design matrix.
        y : array-like
            Response vector.
        sample_weight : array-like, optional
            Sample weights.

        Returns
        -------
        self
        """
        self._reset_cv_fit_state()
        device_request = self._device
        _, cv_backend_name, _, _, _, _ = resolve_cv_backend(device_request, X)
        refit_device = cv_refit_device(device_request, cv_backend_name)

        # Normalize l1_ratio to list
        if isinstance(self.l1_ratio, (list, tuple, np.ndarray)):
            l1_ratios = np.asarray(self.l1_ratio, dtype=np.float64)
        else:
            l1_ratios = np.asarray([self.l1_ratio], dtype=np.float64)

        # Perform CV
        best_alpha, best_l1_ratio, details = _select_elasticnet_params_cv(
            X, y,
            l1_ratios=l1_ratios,
            alphas=self.alphas,
            n_alphas=self._n_alphas,
            alpha_min_ratio=self._alpha_min_ratio,
            cv_folds=self._cv,
            cv_splits=self.cv_splits,
            random_state=self.random_state,
            sample_weight=sample_weight,
            fit_intercept=self._fit_intercept,
            device=device_request,
            max_iter=self._max_iter,
            tol=self._tol,
            return_details=True,
        )

        # Keep candidate results local until the final refit succeeds.
        selected_alpha = float(best_alpha)
        selected_l1_ratio = float(best_l1_ratio)
        cv_results = {
            "mse_path": details["mse_path"],
            "mean_mse": details["mean_mse"],
            "std_mse": details["std_mse"],
            "alphas": details["alphas"],
            "l1_ratios": details["l1_ratios"],
            "best_alpha": selected_alpha,
            "best_l1_ratio": selected_l1_ratio,
        }
        best_score = -float(details["best_mse"])

        # Fit final model on full data with best parameters
        final_model = ElasticNet(
            alpha=selected_alpha,
            l1_ratio=selected_l1_ratio,
            max_iter=self._max_iter,
            tol=self._tol,
            fit_intercept=self._fit_intercept,
            device=refit_device,
            n_jobs=self.n_jobs,
            compute_inference=self._compute_inference_enabled,
            inference_method="debiased",
        )
        final_model.fit(X, y, sample_weight=sample_weight)

        self.alpha_ = selected_alpha
        self.l1_ratio_ = selected_l1_ratio
        self.cv_results_ = cv_results
        self.best_score_ = best_score
        self.coef_ = final_model.coef_.copy()
        self.intercept_ = final_model.intercept_
        self.n_iter_ = final_model.n_iter_
        self.estimator_ = final_model
        self.cv_selected_device_ = refit_device
        self._fitted = True

        return self

    def fit(self, X, y, sample_weight=None):
        """
        Fit Elastic Net model with cross-validation.

        Parameters
        ----------
        X : array-like
            Design matrix (n_samples, n_features).
        y : array-like
            Response vector (n_samples,).
        sample_weight : array-like, optional
            Sample weights.

        Returns
        -------
        self
        """
        return self._fit_cv(X, y, sample_weight=sample_weight)

    def predict(self, X):
        """
        Predict using Elastic Net model.

        Parameters
        ----------
        X : array-like
            Test features.

        Returns
        -------
        y_pred : ndarray
            Predicted values.
        """
        if self.coef_ is None:
            raise ValueError("Model not fitted. Call fit() first.")

        # Delegate to fitted estimator for backend-aware prediction
        if self.estimator_ is not None:
            return self.estimator_.predict(X)
        X_arr = np.asarray(X, dtype=np.float64)
        return X_arr @ self.coef_ + self.intercept_

    def score(self, X, y):
        """
        Return R² score.

        Parameters
        ----------
        X : array-like
            Test features.
        y : array-like
            True values.

        Returns
        -------
        score : float
            R² score.
        """
        # Delegate to fitted estimator for backend-aware scoring
        if self.estimator_ is not None:
            return self.estimator_.score(X, y)
        y_pred = self.predict(X)
        y_arr = np.asarray(y, dtype=np.float64).reshape(-1)

        ss_res = np.sum((y_arr - y_pred) ** 2)
        ss_tot = np.sum((y_arr - np.mean(y_arr)) ** 2)

        if ss_tot == 0.0:
            return 0.0 if ss_res == 0.0 else float('-inf')
        return 1.0 - ss_res / ss_tot
