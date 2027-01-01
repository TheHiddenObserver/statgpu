"""
Kernel Ridge Regression with GPU acceleration.
"""

from __future__ import annotations

from contextlib import nullcontext
import numbers
from typing import Optional, Union

import numpy as np

from statgpu._base import BaseEstimator
from statgpu._config import Device
from statgpu.backends import (
    _to_float_scalar,
    _to_numpy,
    _torch_dev,
    xp_astype,
    xp_eye,
    xp_zeros,
)
from statgpu.backends._utils import (
    _coerce_real_scalar,
    _cupy_asarray_on_device,
    _cupy_dev,
    _is_pandas_object,
    _require_real_array,
)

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


_INVALID_WEIGHT_SCALAR_TYPES = (
    bool,
    np.bool_,
    str,
    bytes,
    bytearray,
    memoryview,
    complex,
    np.complexfloating,
)


def _sequence_contains_invalid_weight_elem(value) -> bool:
    """Recursively inspect plain Python sequences before NumPy type promotion."""
    if isinstance(value, _INVALID_WEIGHT_SCALAR_TYPES):
        return True
    if getattr(value, "dtype", None) is not None:
        return _is_invalid_weight_dtype(value)
    if isinstance(value, (list, tuple)):
        return any(_sequence_contains_invalid_weight_elem(item) for item in value)
    return False


def _is_valid_object_weight_elem(elem) -> bool:
    if isinstance(elem, _INVALID_WEIGHT_SCALAR_TYPES):
        return False
    return isinstance(elem, (int, float, np.integer, np.floating, numbers.Real))


def _is_invalid_weight_dtype(value) -> bool:
    if isinstance(value, _INVALID_WEIGHT_SCALAR_TYPES):
        return True
    if isinstance(value, np.ma.MaskedArray) and np.ma.is_masked(value):
        return True
    dtype = getattr(value, "dtype", None)
    if dtype is not None:
        dtype_str = str(dtype).lower()
        if dtype_str == "category":
            return True
        kind = getattr(dtype, "kind", None)
        if kind is not None:
            if kind in ("i", "u", "f"):
                return False
            if kind == "O":
                return any(
                    not _is_valid_object_weight_elem(elem)
                    for elem in np.asarray(value).ravel()
                )
            return True
        return "bool" in dtype_str or "complex" in dtype_str
    if _cupy_dev(value) is not None or _torch_dev(value) is not None:
        return False
    if isinstance(value, (list, tuple)) and _sequence_contains_invalid_weight_elem(value):
        return True
    try:
        arr = np.asarray(value)
    except Exception:
        return False
    if arr.dtype.kind in ("i", "u", "f"):
        return False
    if arr.dtype.kind == "O":
        return any(not _is_valid_object_weight_elem(elem) for elem in arr.ravel())
    return True


def _align_to_reference_device(arr, ref_arr, xp, backend_name: str, dtype=None):
    """Ensure ``arr`` resides on the exact same device (and optional dtype) as ``ref_arr``."""
    if backend_name == "torch":
        ref_dev = getattr(ref_arr, "device", None)
        if ref_dev is not None:
            if dtype is not None:
                return arr.to(device=ref_dev, dtype=dtype)
            if getattr(arr, "device", None) != ref_dev:
                return arr.to(device=ref_dev)
            return arr
        if dtype is not None:
            return xp_astype(arr, dtype, xp)
        return arr
    if backend_name == "cupy":
        ref_dev = getattr(ref_arr, "device", None)
        if ref_dev is not None:
            target_dtype = dtype if dtype is not None else getattr(arr, "dtype", None)
            return _cupy_asarray_on_device(arr, int(ref_dev.id), dtype=target_dtype)
        if dtype is not None:
            return xp_astype(arr, dtype, xp)
        return arr
    if dtype is not None:
        return xp_astype(arr, dtype, xp)
    return arr


def _device_context(arr, backend_name: str):
    if backend_name == "cupy":
        dev = getattr(arr, "device", None)
        if dev is not None:
            return dev
    return nullcontext()


def _linalg_solve_context(xp):
    if getattr(xp, "__name__", "") == "cupy":
        try:
            import cupyx

            return cupyx.errstate(linalg="raise")
        except Exception:
            return nullcontext()
    return nullcontext()


def _solve_with_jitter(K_reg, rhs, diagonal_scale: float, eye, xp):
    """Solve ``K_reg @ x = rhs`` with diagonal jitter escalation on singularity."""
    xp_linalg_err = getattr(getattr(xp, "linalg", None), "LinAlgError", np.linalg.LinAlgError)
    linalg_errors = (
        (np.linalg.LinAlgError,)
        if xp_linalg_err is np.linalg.LinAlgError
        else (np.linalg.LinAlgError, xp_linalg_err)
    )
    with _linalg_solve_context(xp):
        try:
            return xp.linalg.solve(K_reg, rhs)
        except linalg_errors:
            jitter = max(float(diagonal_scale), 1.0) * 1e-10
            for _ in range(6):
                try:
                    return xp.linalg.solve(K_reg + jitter * eye, rhs)
                except linalg_errors:
                    jitter *= 10.0
            raise ValueError(
                "KernelRidge: regularized kernel matrix is singular even "
                "after jitter escalation. Try increasing alpha."
            )


def _validate_sample_weight(sample_weight, n_samples: int, xp, to_array_fn, ref_arr=None, backend_name: str = "numpy"):
    """Validate 1D finite non-negative sample weights with positive sum."""
    if _is_invalid_weight_dtype(sample_weight):
        raise ValueError("sample_weight must be a 1D finite non-negative numeric array")
    _require_real_array(sample_weight, "sample_weight")
    sw_input = sample_weight
    if _is_pandas_object(sw_input) and hasattr(sw_input, "to_numpy"):
        try:
            sw_input = sw_input.to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "sample_weight must be a 1D finite non-negative numeric array"
            ) from exc
    try:
        w_raw = to_array_fn(sw_input)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "sample_weight must be a 1D finite non-negative numeric array"
        ) from exc
    if _is_invalid_weight_dtype(w_raw):
        raise ValueError("sample_weight must be a 1D finite non-negative numeric array")
    _require_real_array(w_raw, "sample_weight")
    # Align cross-device GPU arrays before casting so CuPy never runs .astype()
    # on a non-current device and genuine device errors are never masked.
    if ref_arr is not None:
        w_aligned = _align_to_reference_device(w_raw, ref_arr, xp, backend_name)
    else:
        w_aligned = w_raw
    ctx = _device_context(ref_arr, backend_name) if ref_arr is not None else nullcontext()
    with ctx:
        try:
            w = xp_astype(w_aligned, xp.float64, xp)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "sample_weight must be a 1D finite non-negative numeric array"
            ) from exc
        if getattr(w, "ndim", None) != 1 or int(w.shape[0]) != int(n_samples):
            raise ValueError(f"sample_weight must be one-dimensional with length {n_samples}")
        if not bool(_to_float_scalar(xp.all(xp.isfinite(w)))):
            raise ValueError("sample_weight must contain only finite values")
        if bool(_to_float_scalar(xp.any(w < 0.0))):
            raise ValueError("sample_weight must be non-negative")
        if xp is np:
            with np.errstate(over="ignore"):
                total = _to_float_scalar(xp.sum(w))
        else:
            total = _to_float_scalar(xp.sum(w))
        if not np.isfinite(total) or total <= 0.0:
            raise ValueError("sample_weight must have a finite positive sum")
    return w


class KernelRidge(BaseEstimator):
    r"""Kernel Ridge Regression.

    Solves the summed-loss RKHS problem:

    .. math::
        \min_{f \in \mathcal{H}} \sum_{i=1}^{n} w_i (y_i - f(x_i))^2 + \alpha \|f\|_{\mathcal{H}}^2

    which reduces to :math:`\boldsymbol{\alpha} = (K + \alpha I)^{-1} \mathbf{y}`
    when ``sample_weight=None`` (:math:`w_i = 1`), and excludes zero-weight rows
    from the weighted dual system when ``sample_weight`` is supplied. Predictions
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

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Finite real training features.
        y : array-like of shape (n_samples,) or (n_samples, n_targets)
            Finite real target values.
        sample_weight : array-like of shape (n_samples,), optional
            Finite non-negative observation weights with positive sum.

        Returns
        -------
        self : KernelRidge
            Fitted estimator.
        """
        alpha = _coerce_real_scalar(
            self.alpha, "alpha must be finite and non-negative"
        )
        if not np.isfinite(alpha) or alpha < 0.0:
            raise ValueError("alpha must be finite and non-negative")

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
                raise ValueError("y must be one- or two-dimensional with one row per X row")

            if not bool(_to_float_scalar(xp.all(xp.isfinite(X_arr)))):
                raise ValueError("X contains NaN or infinite values")
            if not bool(_to_float_scalar(xp.all(xp.isfinite(y_arr)))):
                raise ValueError("y contains NaN or infinite values")

            n_samples = int(X_arr.shape[0])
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

            kernel_params = self._get_kernel_params()
            K = xp_astype(
                pairwise_kernels(X_arr, X_arr, metric=self.kernel, xp=xp, **kernel_params),
                xp.float64,
                xp,
            )

            if w_arr is None:
                eye = xp_eye(n_samples, K.dtype, xp, K)
                K_reg = K + alpha * eye
                diagonal_scale = _to_float_scalar(xp.max(xp.abs(xp.diag(K))))
                dual_coef = _solve_with_jitter(K_reg, y_arr, diagonal_scale, eye, xp)
            else:
                active = w_arr > 0.0
                sw = xp.sqrt(w_arr[active])
                n_active = int(sw.shape[0])
                K_act = K[active][:, active]
                K_w = (sw[:, None] * K_act) * sw[None, :]
                y_w = sw[:, None] * y_arr[active]
                eye = xp_eye(n_active, K_w.dtype, xp, K_w)
                K_reg = K_w + alpha * eye
                diagonal_scale = _to_float_scalar(xp.max(xp.abs(xp.diag(K_w))))
                tilde_c = _solve_with_jitter(K_reg, y_w, diagonal_scale, eye, xp)
                dual_coef = xp_zeros((n_samples, int(y_arr.shape[1])), tilde_c.dtype, xp, tilde_c)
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
        backend_name = self._backend.name

        with _device_context(self.X_fit_, backend_name):
            X_raw = self._to_array(X, backend=backend_name)
            X_arr = _align_to_reference_device(
                X_raw, self.X_fit_, xp, backend_name, dtype=xp.float64
            )
            if X_arr.ndim == 1:
                X_arr = X_arr.reshape(-1, 1)
            if X_arr.ndim != 2 or X_arr.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"X must have {self.n_features_in_} features; got "
                    f"{X_arr.shape[1] if X_arr.ndim == 2 else 'invalid shape'}"
                )
            kernel_params = self._get_kernel_params()
            K_test = xp_astype(
                pairwise_kernels(X_arr, self.X_fit_, metric=self.kernel, xp=xp, **kernel_params),
                xp.float64,
                xp,
            )

            y_pred = K_test @ self.dual_coef_
            # Flatten if single target
            if y_pred.ndim == 2 and y_pred.shape[1] == 1:
                y_pred = y_pred.ravel()
            return y_pred

    def score(self, X, y):
        """Return uniform-average multi-output R-squared."""
        self._check_is_fitted()
        xp = self._xp
        backend_name = self._backend.name

        with _device_context(self.X_fit_, backend_name):
            y_pred = self.predict(X)
            y_raw = self._to_array(y, backend=backend_name)
            y_arr = _align_to_reference_device(
                y_raw, self.X_fit_, xp, backend_name, dtype=xp.float64
            )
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
