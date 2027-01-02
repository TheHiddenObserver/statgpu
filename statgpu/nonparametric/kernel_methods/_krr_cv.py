"""
Cross-validated Kernel Ridge Regression with GPU acceleration.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from statgpu._base import BaseEstimator
from statgpu._config import Device
from statgpu.backends import _to_float_scalar, _to_numpy, _torch_dev, xp_astype, xp_zeros

from statgpu.nonparametric.kernel_methods._kernels import pairwise_kernels
from statgpu.nonparametric.kernel_methods._krr import (
    KernelRidge,
    _align_to_reference_device,
    _collect_kernel_params,
    _device_context,
    _is_invalid_weight_dtype,
    _validate_sample_weight,
)


def _kfold_indices(n_samples: int, n_splits: int, random_state: Optional[int] = None):
    """Generate K-fold train/test index arrays."""
    rng = np.random.RandomState(random_state)
    indices = np.arange(n_samples)
    rng.shuffle(indices)
    fold_sizes = np.full(n_splits, n_samples // n_splits, dtype=np.int64)
    fold_sizes[: n_samples % n_splits] += 1
    current = 0
    folds = []
    for fold_size in fold_sizes:
        start, stop = current, current + fold_size
        test_idx = indices[start:stop]
        train_idx = np.concatenate([indices[:start], indices[stop:]])
        folds.append((train_idx, test_idx))
        current = stop
    return folds


class KernelRidgeCV(BaseEstimator):
    r"""Cross-validated Kernel Ridge Regression.

    Efficiently searches over a grid of regularization parameters using
    eigendecomposition of the kernel matrix.  For a fixed kernel matrix
    :math:`K = Q \Lambda Q^\top`, the solution for any :math:`\alpha` is:

    .. math::
        \boldsymbol{\alpha}(\lambda)
            = Q \, \text{diag}\!\left(\frac{1}{\lambda_i + \lambda}\right)
              Q^\top \mathbf{y}

    This avoids re-solving the linear system for every alpha value. When
    ``sample_weight`` is supplied to :meth:`fit`, fold eigendecompositions,
    validation MSE/R-squared, automatic alpha grids, and the final refit all
    use the weighted summed-loss RKHS objective (with zero-weight rows
    excluded from both training solves and validation scoring).

    Parameters
    ----------
    alphas : array-like, optional
        Regularization strengths to try.  If ``None``, a log-spaced grid
        of 100 values is generated automatically.
    cv : int, default=5
        Number of cross-validation folds.
    kernel : str or callable, default='rbf'
        Kernel metric name or callable.
    gamma : float, optional
        Kernel coefficient for ``'rbf'``, ``'gaussian'``, ``'polynomial'``,
        ``'poly'``, ``'laplacian'``, ``'sigmoid'``, ``'chi2'``, and
        ``'chi-squared'``. Defaults to ``1 / n_features`` (or ``1.0`` for
        chi-squared). When non-None, takes precedence over
        ``kernel_params['gamma']``.
    degree : int, default=3
        Degree for polynomial kernel.
    coef0 : float, default=1
        Independent term for polynomial and sigmoid kernels.
    kernel_params : dict, optional
        Additional parameters for the kernel function.
    random_state : int, optional
        Random state for fold generation.
    device : str or Device, default='auto'
        Computation device.
    n_jobs : int, optional
        Not used; kept for API compatibility.

    Attributes
    ----------
    alpha_ : float
        Best regularization parameter found by cross-validation.
    best_score_ : float
        Mean fold R^2 at the alpha selected by mean validation MSE. It is
        not the metric minimized to select alpha.
    cv_results_ : dict
        Detailed cross-validation results.
    estimator_ : KernelRidge
        Fitted KernelRidge model with the best alpha.
    dual_coef_ : ndarray
        Dual coefficients of the fitted model (shortcut).
    X_fit_ : ndarray
        Training data (shortcut).

    Notes
    -----
    Use strictly positive alpha candidates when fold kernels may be singular.
    A zero alpha can produce nonfinite CV MSE and still be selected. Check
    cv_results_["mean_mse"] and best_score_ for finiteness before interpreting
    the selection; a returned fitted estimator is not sufficient evidence.

    """

    def __init__(
        self,
        alphas: Optional[np.ndarray] = None,
        cv: int = 5,
        kernel: Union[str, callable] = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1,
        kernel_params: Optional[dict] = None,
        random_state: Optional[int] = None,
        device: Union[str, Device] = Device.AUTO,
        n_jobs: Optional[int] = None,
    ):
        super().__init__(device=device, n_jobs=n_jobs)
        self.alphas = alphas
        self.cv = cv
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params
        self.random_state = random_state

        # Fitted attributes
        self.alpha_ = None
        self.best_score_ = None
        self.cv_results_ = None
        self.estimator_ = None
        self.dual_coef_ = None
        self.X_fit_ = None

    def _get_kernel_params(self):
        """Collect kernel-specific parameters."""
        return _collect_kernel_params(
            self.kernel, self.gamma, self.degree, self.coef0, self.kernel_params
        )

    def _generate_alpha_grid(self, eigvals):
        """Generate log-spaced alpha grid based on eigenvalue range.

        Parameters
        ----------
        eigvals : ndarray
            Eigenvalues of the kernel matrix.

        Returns
        -------
        alphas : ndarray
            Log-spaced alpha values.
        """
        eig_np = _to_numpy(eigvals).ravel()
        lambda_max = float(np.max(eig_np))
        lambda_min = float(np.min(eig_np[eig_np > 1e-12])) if np.any(eig_np > 1e-12) else 1e-6

        alpha_max = max(lambda_max * 10.0, 1.0)
        alpha_min = max(lambda_min * 1e-3, 1e-8)

        if alpha_min >= alpha_max:
            alpha_min = alpha_max * 1e-4

        return np.logspace(
            np.log10(alpha_min),
            np.log10(alpha_max),
            num=100,
            dtype=np.float64,
        )

    def fit(self, X, y, sample_weight=None):
        """Fit KernelRidgeCV model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Training data.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Target values.
        sample_weight : array-like of shape (n_samples,), optional
            Non-negative finite observation weights with positive sum. When
            provided, fold fits optimize the weighted summed-loss RKHS
            objective, validation MSE/R^2 are weighted by fold validation
            weights, and the final refit uses the full sample weights.

        Returns
        -------
        self
        """
        # Resolve backend
        backend = self._get_backend()
        xp = backend.xp
        to_array = lambda arr: self._to_array(arr, backend=backend.name)

        X_raw = to_array(X)
        with _device_context(X_raw, backend.name):
            X_arr = xp_astype(X_raw, xp.float64, xp)
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
                raise ValueError("X must be a non-empty two-dimensional array")

            y_arr = _align_to_reference_device(
                to_array(y), X_arr, xp, backend.name, dtype=xp.float64
            )
            if y_arr.ndim == 1:
                y_arr = y_arr.reshape(-1, 1)

            if y_arr.ndim != 2 or y_arr.shape[0] != X_arr.shape[0]:
                raise ValueError("y must have one row per X row")
            if not bool(_to_float_scalar(xp.all(xp.isfinite(X_arr)))):
                raise ValueError("X contains NaN or infinite values")
            if not bool(_to_float_scalar(xp.all(xp.isfinite(y_arr)))):
                raise ValueError("y contains NaN or infinite values")

            n_samples = int(X_arr.shape[0])
            n_targets = int(y_arr.shape[1])
            w_arr = None
            if sample_weight is not None:
                w_arr = _validate_sample_weight(
                    sample_weight,
                    n_samples,
                    xp,
                    to_array,
                    ref_arr=X_arr,
                    backend_name=backend.name,
                )

            if isinstance(self._cv, bool) or not isinstance(self._cv, (int, np.integer)):
                raise ValueError("cv must be an integer")
            n_folds = int(self._cv)
            if n_folds < 2 or n_folds > n_samples:
                raise ValueError("cv must satisfy 2 <= cv <= n_samples")

            # Compute full kernel matrix once
            kernel_params = self._get_kernel_params()
            K = xp_astype(
                pairwise_kernels(X_arr, X_arr, metric=self.kernel, xp=xp, **kernel_params),
                xp.float64,
                xp,
            )

            # Generate alpha grid if not provided.  Only eigenvalues are needed;
            # avoid materializing a full eigenvector matrix that the CV loop never uses.
            alphas_np = self.alphas
            if alphas_np is None:
                if w_arr is None:
                    eigvals = xp.linalg.eigvalsh(K)
                else:
                    active_all = w_arr > 0.0
                    sw_all = xp.sqrt(w_arr[active_all])
                    K_all_w = (sw_all[:, None] * K[active_all][:, active_all]) * sw_all[None, :]
                    eigvals = xp.linalg.eigvalsh(K_all_w)
                alphas_np = self._generate_alpha_grid(eigvals)
            else:
                if _is_invalid_weight_dtype(alphas_np):
                    raise ValueError(
                        "alphas must be a non-empty finite non-negative array"
                    )
                try:
                    alphas_np = np.asarray(_to_numpy(alphas_np), dtype=np.float64).ravel()
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        "alphas must be a non-empty finite non-negative array"
                    ) from exc
            if alphas_np.size == 0 or not np.all(np.isfinite(alphas_np)) or np.any(alphas_np < 0):
                raise ValueError("alphas must be a non-empty finite non-negative array")
            n_alphas = alphas_np.shape[0]

            # K-fold CV
            folds = _kfold_indices(n_samples, n_folds, random_state=self.random_state)

            # mse_table: (n_alphas, n_folds, n_targets)
            mse_table = xp_zeros((n_alphas, n_folds, n_targets), xp.float64, xp, X_arr)
            r2_table = xp_zeros((n_alphas, n_folds, n_targets), xp.float64, xp, X_arr)

            # Detect torch backend for GPU-accelerated CV
            _is_torch = hasattr(K, 'device') and hasattr(K, 'is_cuda') and not hasattr(K, 'get')

            for fi, (train_idx, test_idx) in enumerate(folds):
                K_train = K[train_idx][:, train_idx]
                y_train = y_arr[train_idx]
                y_test = y_arr[test_idx]
                K_test = K[test_idx][:, train_idx]

                sw_tr = None
                w_val_norm = None
                if w_arr is not None:
                    w_train = w_arr[train_idx]
                    w_test = w_arr[test_idx]
                    w_train_sum = _to_float_scalar(xp.sum(w_train))
                    w_test_sum = _to_float_scalar(xp.sum(w_test))
                    if not np.isfinite(w_train_sum) or w_train_sum <= 0.0:
                        raise ValueError(
                            "Each CV training fold must have positive total sample_weight"
                        )
                    if not np.isfinite(w_test_sum) or w_test_sum <= 0.0:
                        raise ValueError(
                            "Each CV validation fold must have positive total sample_weight"
                        )
                    active_tr = w_train > 0.0
                    active_va = w_test > 0.0
                    sw_tr = xp.sqrt(w_train[active_tr])
                    K_train = (sw_tr[:, None] * K_train[active_tr][:, active_tr]) * sw_tr[None, :]
                    y_train = sw_tr[:, None] * y_train[active_tr]
                    K_test = K_test[active_va][:, active_tr]
                    y_test = y_test[active_va]
                    w_val_norm = w_test[active_va] / w_test_sum

                if _is_torch and K.is_cuda:
                    import torch
                    # Full GPU path: eigendecomposition + batched alpha sweep
                    fold_eigvals, fold_Q = torch.linalg.eigh(K_train)
                    Qt_y_fold = fold_Q.T @ y_train  # (n_active_train, n_targets)

                    # Vectorized alpha sweep: (n_alphas, n_active_train)
                    alphas_t = torch.asarray(alphas_np, dtype=torch.float64, device=K.device)
                    inv_diag = 1.0 / (fold_eigvals[None, :] + alphas_t[:, None])

                    # dual_coefs: (n_alphas, n_active_train, n_targets)
                    weighted = inv_diag[:, :, None] * Qt_y_fold[None, :, :]
                    dual_coefs = fold_Q @ weighted
                    if sw_tr is not None:
                        dual_coefs = sw_tr[None, :, None] * dual_coefs

                    # Predict: K_test @ dual_coefs -> (n_alphas, n_active_test, n_targets)
                    y_pred = torch.matmul(K_test.unsqueeze(0), dual_coefs)
                    residuals = y_pred - y_test[None, :, :]
                    if w_val_norm is None:
                        mse_vals = torch.mean(residuals ** 2, dim=1)  # (n_alphas, n_targets)
                        y_var = torch.mean((y_test - torch.mean(y_test, dim=0)) ** 2, dim=0)
                    else:
                        mse_vals = torch.sum(w_val_norm[None, :, None] * (residuals ** 2), dim=1)
                        y_mean_w = torch.sum(w_val_norm[:, None] * y_test, dim=0)
                        y_var = torch.sum(w_val_norm[:, None] * ((y_test - y_mean_w) ** 2), dim=0)

                    mse_table[:, fi, :] = mse_vals
                    safe_y_var = torch.where(y_var > 0, y_var, torch.ones_like(y_var))
                    r2_table[:, fi, :] = torch.where(
                        y_var[None, :] > 0,
                        1.0 - mse_vals / safe_y_var[None, :],
                        torch.where(mse_vals <= 1e-15, 1.0, 0.0),
                    )
                else:
                    # NumPy and CuPy path: vectorized alpha sweep on device
                    fold_eigvals, fold_Q = xp.linalg.eigh(K_train)
                    Qt_y_fold = fold_Q.T @ y_train  # (n_active_train, n_targets)

                    # Vectorized alpha sweep: (n_alphas, n_active_train)
                    alphas_dev = xp.asarray(alphas_np, dtype=xp.float64)
                    inv_diag = 1.0 / (fold_eigvals[None, :] + alphas_dev[:, None])

                    # dual_coefs: (n_alphas, n_active_train, n_targets)
                    weighted = inv_diag[:, :, None] * Qt_y_fold[None, :, :]

                    # Q @ weighted for each alpha: (a, m, t) = sum_n Q[m,n] * weighted[a,n,t]
                    dual_coefs = xp.einsum('mn,ant->amt', fold_Q, weighted)
                    if sw_tr is not None:
                        dual_coefs = sw_tr[None, :, None] * dual_coefs

                    # Predict: K_test @ dual_coefs for each alpha
                    if n_targets == 1:
                        y_pred = (K_test @ dual_coefs[:, :, 0].T).T  # (a, n_active_test)
                        residuals = y_pred - y_test.ravel()[None, :]
                        if w_val_norm is None:
                            mse_vals = xp.mean(residuals ** 2, axis=1, keepdims=True)
                        else:
                            mse_vals = xp.sum(
                                w_val_norm[None, :] * (residuals ** 2), axis=1, keepdims=True
                            )
                    else:
                        y_pred = xp.einsum('tm,amk->atk', K_test, dual_coefs)
                        residuals = y_pred - y_test[None, :, :]
                        if w_val_norm is None:
                            mse_vals = xp.mean(residuals ** 2, axis=1)
                        else:
                            mse_vals = xp.sum(w_val_norm[None, :, None] * (residuals ** 2), axis=1)

                    mse_table[:, fi, :] = mse_vals
                    if w_val_norm is None:
                        y_var = xp.mean((y_test - xp.mean(y_test, axis=0)) ** 2, axis=0)
                    else:
                        y_mean_w = xp.sum(w_val_norm[:, None] * y_test, axis=0)
                        y_var = xp.sum(w_val_norm[:, None] * ((y_test - y_mean_w) ** 2), axis=0)
                    safe_y_var = xp.where(y_var > 0, y_var, 1.0)
                    r2_table[:, fi, :] = xp.where(
                        y_var[None, :] > 0,
                        1.0 - mse_vals / safe_y_var[None, :],
                        xp.where(mse_vals <= 1e-15, 1.0, 0.0),
                    )

            # Mean metrics across folds: (n_alphas, n_targets)
            mean_mse = xp.mean(mse_table, axis=1)
            mean_r2 = xp.mean(r2_table, axis=1)

            # For single target, select best alpha by mean MSE
            if n_targets == 1:
                mean_mse_1d = mean_mse[:, 0]
                best_idx = int(xp.argmin(mean_mse_1d).item())
            else:
                # Average across targets for selection
                mean_mse_avg = xp.mean(mean_mse, axis=1)
                best_idx = int(xp.argmin(mean_mse_avg).item())

            best_alpha = float(alphas_np[best_idx])
            best_score = float(xp.mean(mean_r2[best_idx]).item())
            cv_results = {
                "alphas": alphas_np,
                "mean_mse": _to_numpy(mean_mse),
                "mse_table": _to_numpy(mse_table),
                "mean_r2": _to_numpy(mean_r2),
                "r2_table": _to_numpy(r2_table),
                "best_alpha": best_alpha,
                "best_score": best_score,
            }

        # Refit into a local estimator first so a refit failure cannot corrupt
        # any previously fitted state on ``self``.
        estimator = KernelRidge(
            alpha=best_alpha,
            kernel=self.kernel,
            gamma=self.gamma,
            degree=self.degree,
            coef0=self.coef0,
            kernel_params=self.kernel_params,
            device=self._device,
        )
        estimator.fit(X, y, sample_weight=sample_weight)

        # Commit atomically after the final refit succeeds
        self.alpha_ = best_alpha
        self.best_score_ = best_score
        self.cv_results_ = cv_results
        self.estimator_ = estimator
        self.dual_coef_ = estimator.dual_coef_
        self.X_fit_ = estimator.X_fit_
        self._xp = estimator._xp

        self._fitted = True
        return self

    def predict(self, X):
        """Predict using the best Kernel Ridge model.

        Parameters
        ----------
        X : array-like of shape (n_samples_test, n_features)

        Returns
        -------
        y_pred : ndarray
        """
        self._check_is_fitted()
        return self.estimator_.predict(X)

    def score(self, X, y):
        """Return R^2 score using the best Kernel Ridge model.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
        y : array-like of shape (n_samples,) or (n_samples, n_targets)

        Returns
        -------
        score : float
        """
        self._check_is_fitted()
        return self.estimator_.score(X, y)

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        params = super().get_params(deep=deep)
        params.update({
            "alphas": self.alphas,
            "cv": self.cv,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "kernel_params": self.kernel_params,
            "random_state": self.random_state,
        })
        return params

    def set_params(self, **params):
        """Set parameters for this estimator."""
        super().set_params(**params)
        for key in ("alphas", "cv", "kernel", "gamma", "degree", "coef0",
                     "kernel_params", "random_state"):
            if key in params:
                setattr(self, key, params[key])
        return self
