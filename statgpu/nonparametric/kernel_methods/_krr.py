"""
Kernel Ridge Regression with GPU acceleration.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from statgpu._base import BaseEstimator
from statgpu._config import Device
from statgpu.backends import (
    _LINALG_ERRORS,
    _to_float_scalar,
    _to_numpy,
    _torch_dev,
    xp_astype,
    xp_eye,
    xp_zeros,
)
from statgpu.backends._utils import _cupy_dev, _require_real_array

from statgpu.nonparametric.kernel_methods._kernels import pairwise_kernels


_GAMMA_KERNELS = frozenset({
    "rbf",
    "gaussian",
    "polynomial",
    "poly",
    "laplacian",
    "sigmoid",
    "chi2",
    "chi-squared",
})


def _collect_kernel_params(kernel, gamma, degree, coef0, kernel_params):
    """Collect kernel-specific parameters for pairwise_kernels dispatch."""
    params = {}
    if kernel_params is not None:
        params.update(kernel_params)
    # Only pass gamma/degree/coef0 for kernels that use them; explicit
    # non-None constructor gamma takes precedence over kernel_params["gamma"].
    k = str(kernel).strip().lower() if isinstance(kernel, str) else ""
    if k in _GAMMA_KERNELS:
        if gamma is not None:
            params["gamma"] = gamma
    if k in ("polynomial", "poly", "sigmoid"):
        if degree != 3 and k in ("polynomial", "poly"):
            params["degree"] = degree
        if coef0 != 1:
            params["coef0"] = coef0
    return params


def _is_bool_array_like(value) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        if getattr(dtype, "kind", None) == "b":
            return True
        if str(dtype).endswith("bool"):
            return True
        return False
    if _cupy_dev(value) is not None or _torch_dev(value) is not None:
        return False
    try:
        arr = np.asarray(value)
    except Exception:
        return False
    return arr.dtype.kind == "b"


def _validate_sample_weight(sample_weight, n_samples: int, xp, to_array_fn):
    """Validate 1D finite non-negative sample weights with positive sum."""
    if _is_bool_array_like(sample_weight):
        raise ValueError("sample_weight must be a 1D finite non-negative numeric array")
    _require_real_array(sample_weight, "sample_weight")
    try:
        w_raw = to_array_fn(sample_weight)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "sample_weight must be a 1D finite non-negative numeric array"
        ) from exc
    if _is_bool_array_like(w_raw):
        raise ValueError("sample_weight must be a 1D finite non-negative numeric array")
    _require_real_array(w_raw, "sample_weight")
    w = xp_astype(w_raw, xp.float64, xp)
    if getattr(w, "ndim", None) != 1 or int(w.shape[0]) != int(n_samples):
        raise ValueError(f"sample_weight must be one-dimensional with length {n_samples}")
    if not bool(_to_float_scalar(xp.all(xp.isfinite(w)))):
        raise ValueError("sample_weight must contain only finite values")
    if bool(_to_float_scalar(xp.any(w < 0.0))):
        raise ValueError("sample_weight must be non-negative")
    total = _to_float_scalar(xp.sum(w))
    if not np.isfinite(total) or total <= 0.0:
        raise ValueError("sample_weight must have a finite positive sum")
    return w


class KernelRidge(BaseEstimator):
    r"""Kernel Ridge Regression.

    Solves the dual problem:

    .. math::
        \boldsymbol{\alpha} = (K + \alpha I)^{-1} \mathbf{y}

    where :math:`K` is the kernel matrix of the training data.  Predictions
    are computed as :math:`\hat{y} = K_{\text{test}} \boldsymbol{\alpha}`.

    Parameters
    ----------
    alpha : float, default=1.0
        Regularization strength.
    kernel : str or callable, default='rbf'
        Kernel metric name (``'rbf'``, ``'linear'``, ``'polynomial'``,
        ``'laplacian'``, ``'sigmoid'``, ``'cosine'``, ``'chi2'``,
        ``'chi-squared'``) or a callable.
    gamma : float, optional
        Kernel coefficient for ``'rbf'``, ``'gaussian'``, ``'polynomial'``,
        ``'poly'``, ``'laplacian'``, ``'sigmoid'``, ``'chi2'``, and
        ``'chi-squared'``. Defaults to ``1 / n_features`` (or ``1.0`` for
        chi-squared). When non-None, takes precedence over
        ``kernel_params['gamma']``.
    degree : int, default=3
        Degree for the polynomial kernel.
    coef0 : float, default=1
        Independent term for polynomial and sigmoid kernels.
    kernel_params : dict, optional
        Additional parameters passed to the kernel function.
    device : str or Device, default='auto'
        Computation device.
    n_jobs : int, optional
        Not used; kept for API compatibility.

    Attributes
    ----------
    dual_coef_ : ndarray of shape (n_samples, n_targets)
        Dual coefficients in the kernel space; a vector response has one column.
    X_fit_ : ndarray of shape (n_samples, n_features)
        Training data stored for prediction.

    Notes
    -----
    Finite input does not guarantee a finite computed kernel. Polynomial
    kernels can overflow; nonfinite kernel/decomposition values can currently
    produce a fitted object with NaN learned arrays and predictions. Use finite
    applicable kernel controls, check learned arrays and outputs for finiteness,
    and discard a nonfinite fit. Increasing regularization does not repair an
    already nonfinite kernel; revise feature scaling/kernel settings and refit.
    """

    def __init__(
        self,
        alpha: float = 1.0,
        kernel: Union[str, callable] = "rbf",
        gamma: Optional[float] = None,
        degree: int = 3,
        coef0: float = 1,
        kernel_params: Optional[dict] = None,
        device: Union[str, Device] = Device.AUTO,
        n_jobs: Optional[int] = None,
    ):
        super().__init__(device=device, n_jobs=n_jobs)
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.kernel_params = kernel_params

        # Fitted attributes
        self.dual_coef_ = None
        self.X_fit_ = None
        self._xp = None
        self._backend = None

    def _get_kernel_params(self):
        """Collect kernel-specific parameters."""
        return _collect_kernel_params(
            self.kernel, self.gamma, self.degree, self.coef0, self.kernel_params
        )

    def fit(self, X, y, sample_weight=None):
        """Fit Kernel Ridge Regression and return self.

        Solves the summed-loss RKHS objective
        ``sum_i w_i (y_i - f(x_i))^2 + alpha * ||f||_H^2`` where ``w_i = 1``
        when ``sample_weight=None``. Zero-weight rows are excluded from the
        weighted linear system and receive zero dual coefficients; scaling all
        weights by ``s > 0`` is equivalent to scaling ``alpha`` by ``1 / s``.
        """
        alpha = float(self.alpha)
        if not np.isfinite(alpha) or alpha < 0:
            raise ValueError("alpha must be finite and non-negative")

        backend = self._get_backend()
        xp = backend.xp
        to_array = lambda arr: self._to_array(arr, backend=backend.name)

        X_arr = xp_astype(to_array(X), xp.float64, xp)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2 or X_arr.shape[0] == 0 or X_arr.shape[1] == 0:
            raise ValueError("X must be a non-empty two-dimensional array")

        y_arr = xp_astype(to_array(y), xp.float64, xp)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        if y_arr.ndim != 2 or y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("y must be one- or two-dimensional with one row per X row")

        if not bool(_to_float_scalar(xp.all(xp.isfinite(X_arr)))):
            raise ValueError("X contains NaN or infinite values")
        if not bool(_to_float_scalar(xp.all(xp.isfinite(y_arr)))):
            raise ValueError("y contains NaN or infinite values")

        n_samples = int(X_arr.shape[0])
        w_arr = None
        if sample_weight is not None:
            w_arr = _validate_sample_weight(sample_weight, n_samples, xp, to_array)

        kernel_params = self._get_kernel_params()
        K = pairwise_kernels(X_arr, X_arr, metric=self.kernel, xp=xp, **kernel_params)

        if w_arr is None:
            eye = xp_eye(n_samples, K.dtype, xp, K)
            K_reg = K + alpha * eye
            try:
                dual_coef = xp.linalg.solve(K_reg, y_arr)
            except _LINALG_ERRORS:
                diagonal_scale = _to_float_scalar(xp.max(xp.abs(xp.diag(K))))
                jitter = max(diagonal_scale, 1.0) * 1e-10
                for _ in range(6):
                    try:
                        dual_coef = xp.linalg.solve(K_reg + jitter * eye, y_arr)
                        break
                    except _LINALG_ERRORS:
                        jitter *= 10.0
                else:
                    raise ValueError(
                        "KernelRidge: regularized kernel matrix is singular even "
                        "after jitter escalation. Try increasing alpha."
                    )
        else:
            active = w_arr > 0.0
            sw = xp.sqrt(w_arr[active])
            n_active = int(sw.shape[0])
            K_act = K[active][:, active]
            K_w = (sw[:, None] * K_act) * sw[None, :]
            y_w = sw[:, None] * y_arr[active]
            eye = xp_eye(n_active, K.dtype, xp, K)
            K_reg = K_w + alpha * eye
            try:
                tilde_c = xp.linalg.solve(K_reg, y_w)
            except _LINALG_ERRORS:
                diagonal_scale = _to_float_scalar(xp.max(xp.abs(xp.diag(K_w))))
                jitter = max(diagonal_scale, 1.0) * 1e-10
                for _ in range(6):
                    try:
                        tilde_c = xp.linalg.solve(K_reg + jitter * eye, y_w)
                        break
                    except _LINALG_ERRORS:
                        jitter *= 10.0
                else:
                    raise ValueError(
                        "KernelRidge: regularized kernel matrix is singular even "
                        "after jitter escalation. Try increasing alpha."
                    )
            dual_coef = xp_zeros((n_samples, int(y_arr.shape[1])), K.dtype, xp, K)
            dual_coef[active] = sw[:, None] * tilde_c

        self._backend = backend
        self._xp = xp
        self.dual_coef_ = dual_coef
        self.X_fit_ = X_arr
        self.n_features_in_ = int(X_arr.shape[1])
        self._fitted = True
        return self

    def predict(self, X):
        """Predict using the kernel ridge model.

        Parameters
        ----------
        X : array-like of shape (n_samples_test, n_features)

        Returns
        -------
        y_pred : ndarray of shape (n_samples_test,) or (n_samples_test, n_targets)
        """
        self._check_is_fitted()
        xp = self._xp

        X_arr = xp_astype(self._to_array(X), xp.float64, xp)
        if X_arr.ndim == 1:
            X_arr = X_arr.reshape(-1, 1)
        if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X must have {self.n_features_in_} features; got "
                f"{X_arr.shape[1] if X_arr.ndim == 2 else 'invalid shape'}"
            )
        kernel_params = self._get_kernel_params()
        K_test = pairwise_kernels(X_arr, self.X_fit_, metric=self.kernel, xp=xp, **kernel_params)

        y_pred = K_test @ self.dual_coef_
        # Flatten if single target
        if y_pred.ndim == 2 and y_pred.shape[1] == 1:
            y_pred = y_pred.ravel()
        return y_pred

    def score(self, X, y):
        """Return uniform-average multi-output R-squared."""
        self._check_is_fitted()
        xp = self._xp

        y_pred = self.predict(X)
        y_arr = xp_astype(self._to_array(y), xp.float64, xp)
        if y_arr.ndim == 1:
            y_arr = y_arr.reshape(-1, 1)
        if y_pred.ndim == 1:
            y_pred = y_pred.reshape(-1, 1)
        if y_arr.shape != y_pred.shape:
            raise ValueError(
                f"y has shape {tuple(y_arr.shape)} but predictions have shape "
                f"{tuple(y_pred.shape)}"
            )

        ss_res = xp.sum((y_arr - y_pred) ** 2, axis=0)
        ss_tot = xp.sum((y_arr - xp.mean(y_arr, axis=0)) ** 2, axis=0)
        ss_res_np = np.asarray(_to_numpy(ss_res), dtype=np.float64)
        ss_tot_np = np.asarray(_to_numpy(ss_tot), dtype=np.float64)
        scores = np.empty_like(ss_res_np)
        nonconstant = ss_tot_np > 0.0
        scores[nonconstant] = 1.0 - ss_res_np[nonconstant] / ss_tot_np[nonconstant]
        scores[~nonconstant] = np.where(ss_res_np[~nonconstant] <= 1e-15, 1.0, 0.0)
        return float(np.mean(scores))

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        params = super().get_params(deep=deep)
        params.update({
            "alpha": self.alpha,
            "kernel": self.kernel,
            "gamma": self.gamma,
            "degree": self.degree,
            "coef0": self.coef0,
            "kernel_params": self.kernel_params,
        })
        return params

    def set_params(self, **params):
        """Set parameters for this estimator."""
        super().set_params(**params)
        for key in ("alpha", "kernel", "gamma", "degree", "coef0", "kernel_params"):
            if key in params:
                setattr(self, key, params[key])
        return self
