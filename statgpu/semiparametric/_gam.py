"""
Generalized Additive Model (GAM) with GPU support.

Implements GAM using penalized B-splines with automatic smoothing
parameter selection via Generalized Cross-Validation (GCV).
"""

from __future__ import annotations

__all__ = ["GAM"]

import numpy as np
from typing import Optional, Union

from statgpu._base import BaseEstimator
from statgpu._config import Device
from statgpu.backends import _torch_dev, _to_numpy, xp_zeros, xp_ones, xp_asarray, xp_copy
from statgpu.nonparametric.splines._bspline_basis import bspline_basis
from statgpu.nonparametric.splines._penalized import (
    difference_penalty,
    penalized_ls,
    generalized_cross_validation,
    select_lambda_gcv,
)


class GAM(BaseEstimator):
    """
    Generalized Additive Model (GAM) using penalized B-splines.

    Fits a smooth function for each feature using B-spline basis with
    a difference penalty for smoothness. Smoothing parameters can be
    specified or automatically selected via GCV.

    The model is: y = alpha + sum_j f_j(x_j) + epsilon

    where each f_j is represented as a penalized B-spline.

    Parameters
    ----------
    n_splines : int, default=20
        Requested basis count per feature, greater than degree + 1. Duplicate
        interior knots can reduce the actual count.
    degree : int, default=3
        Degree of B-spline basis (3 = cubic).
    lam : float or None, default=None
        Smoothing parameter. If None, automatically selected via GCV.
    penalty_order : int, default=2
        Positive difference order, smaller than each actual basis count.
        This penalizes adjacent basis coefficients, not the spline degree.
    knot_method : {'quantile', 'uniform'}, default='quantile'
        Interior-knot placement. Use these lowercase spellings.
    gamma : float, default=1.0
        Positive finite effective-degrees-of-freedom multiplier in GCV.
        It does not change the objective when lam is fixed.
    device : str or Device, default='auto'
        Computation device: 'cpu', 'cuda', 'torch', or 'auto'. Explicit GPU
        devices require their corresponding CUDA backend.
    n_jobs : int or None, default=None
        Shared estimator option; GAM does not use it to parallelize fitting.

    Attributes
    ----------
    coef_ : backend array, shape (1 + sum(n_basis_j),)
        Float64 intercept and centered spline-basis coefficients. The actual
        basis count n_basis_j can be smaller than n_splines for tied features.
    intercept_ : float
        Intercept term; large-lambda stabilization can shrink it below the
        response mean despite the intended unpenalized-intercept objective.
    edf_ : float
        Total effective degrees of freedom.
    gcv_score_ : float or None
        Minimum searched GCV score, or None when lam was fixed.
    lam_ : float
        Smoothing parameter used (after auto-selection if applicable).
    knots_ : list of arrays
        Interior knots for each feature.
    n_features_ : int
        Number of features in training data.

    Notes
    -----
    This is a continuous-response penalized least-squares model. It has no
    family/link, weighted-fit objective, coefficient inference, or confidence
    bands. Inputs and basis calculations use float64; predict returns a host
    NumPy array even after GPU fitting. Refit after changing parameters.
    Automatic smoothing selection can return a nonfinite gcv_score_ when
    no grid candidate is valid; treat that as a failed selection.
    Trace-scaled diagonal stabilization also penalizes intended nullspace
    directions. At large finite lam it can materially shrink the intercept
    and change the stated objective, even with finite predictions/GCV.
    Check training-mean preservation and original-objective stationarity;
    independently validate fits in that regime. Changing lam changes the
    statistical model, rather than repairing the solver.
    Some parameter changes or failed refits can leave stale/mixed fitted
    arrays; create a fresh instance after a failed basis construction.

    Examples
    --------
    >>> import numpy as np
    >>> from statgpu.semiparametric import GAM
    >>> X = np.random.randn(100, 3)
    >>> y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + np.random.randn(100) * 0.1
    >>> gam = GAM(n_splines=15, lam=1.0)
    >>> gam.fit(X, y)
    >>> y_pred = gam.predict(X)
    """

    def __init__(
        self,
        n_splines: int = 20,
        degree: int = 3,
        lam: Optional[float] = None,
        penalty_order: int = 2,
        knot_method: str = "quantile",
        gamma: float = 1.0,
        device: Union[str, Device] = Device.AUTO,
        n_jobs: Optional[int] = None,
    ):
        super().__init__(device=device, n_jobs=n_jobs)
        self.n_splines = n_splines
        self.degree = degree
        self.lam = lam
        self.penalty_order = penalty_order
        self.knot_method = knot_method
        self.gamma = gamma

        # Fitted attributes
        self.coef_ = None
        self.intercept_ = None
        self.edf_ = None
        self.gcv_score_ = None
        self.lam_ = None
        self.knots_ = None
        self.n_features_ = None

    def _get_xp(self):
        """Get the array module for computation.

        Returns ``backend.xp`` (the raw array module) so callers can use
        ``xp.asarray`` etc. directly.  Delegates to the parent's
        ``_get_backend()`` which returns a ``BackendBase`` with correct
        device/dtype handling.
        """
        backend = super()._get_backend(backend='auto')
        return backend.xp

    def _create_knots(self, x_col, n_splines, xp):
        """
        Create interior knots for a feature.

        Parameters
        ----------
        x_col : array, shape (n,)
            Feature values.
        n_splines : int
            Number of basis functions.
        xp : module
            Array module.

        Returns
        -------
        knots : array, shape (n_splines - degree - 1,)
            Interior knots.
        """
        n_interior = n_splines - self.degree - 1

        if n_interior <= 0:
            raise ValueError(
                f"n_splines ({n_splines}) must be greater than degree ({self.degree}) + 1"
            )

        # Quantile interpolation and duplicate removal remain on the input
        # backend. Only the scalar endpoints of uniform spacing cross to host.
        options = {"dtype": xp.float64}
        if xp.__name__ == "torch":
            options["device"] = x_col.device
        if self.knot_method == "uniform":
            knots = xp.linspace(float(xp.min(x_col)), float(xp.max(x_col)),
                                n_interior + 2, **options)[1:-1]
        else:
            probabilities = xp.linspace(0.0, 1.0, n_interior + 2, **options)[1:-1]
            knots = xp.quantile(x_col, probabilities)
        return xp.unique(knots)

    def _build_basis(self, X, xp):
        """
        Build combined basis matrix for all features.

        Parameters
        ----------
        X : array, shape (n, p)
            Input features.
        xp : module
            Array module.

        Returns
        -------
        B : array, shape (n, 1 + sum(n_basis_j))
            Combined basis matrix with intercept column.
        penalty : array, shape (1 + sum(n_basis_j), 1 + sum(n_basis_j))
            Block-diagonal penalty matrix (intercept not penalized).
        """
        n, p = X.shape
        basis_blocks = []
        penalty_blocks = []
        total_basis = 0

        for j in range(p):
            x_col = X[:, j]

            # Create knots for this feature
            knots_j = self._create_knots(x_col, self.n_splines, xp)
            self.knots_.append(knots_j)

            # Store training boundary for prediction
            self._boundary_lo_.append(float(xp.min(x_col)))
            self._boundary_hi_.append(float(xp.max(x_col)))

            # Build B-spline basis
            B_j = bspline_basis(x_col, knots_j, degree=self.degree, xp=xp)
            n_basis_j = B_j.shape[1]

            # Build penalty matrix
            S_j = difference_penalty(self.penalty_order, n_basis_j, xp)

            basis_blocks.append(B_j)
            penalty_blocks.append(S_j)
            total_basis += n_basis_j

        # Combine basis matrices: [1, B_1, B_2, ..., B_p]
        intercept_col = xp_ones((n, 1), xp.float64, xp, X)
        B = xp.hstack([intercept_col] + basis_blocks)

        # Block-diagonal penalty with intercept dimension (not penalized)
        # Size: (1 + total_basis, 1 + total_basis) to match B
        full_size = 1 + total_basis
        penalty = xp_zeros((full_size, full_size), xp.float64, xp, X)
        offset = 1  # Skip intercept (row/col 0)
        for S_j in penalty_blocks:
            n_j = S_j.shape[0]
            penalty[offset:offset + n_j, offset:offset + n_j] = S_j
            offset += n_j

        return B, penalty

    def fit(self, X, y=None, sample_weight=None):
        """
        Fit the GAM model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features) or (n_samples,)
            Finite real training data. A vector supplies one feature; constant
            features cannot define a smooth term. Converted to float64.
        y : array-like, shape (n_samples,) or (n_samples, 1)
            Finite continuous response. A single column is flattened.
        sample_weight : None, default=None
            Not supported; passing a finite non-None value raises
            ``NotImplementedError`` (non-finite values are rejected earlier with
            ``ValueError`` by ``BaseEstimator``'s finite-input guard). Only
            unweighted penalized least-squares fitting is implemented. Unknown
            keyword arguments raise ``TypeError``.

        Returns
        -------
        self : GAM
            Fitted model.
        """
        if sample_weight is not None:
            raise NotImplementedError(
                "GAM.fit does not support sample_weight; "
                "only unweighted penalized least-squares fitting is implemented."
            )
        if y is None:
            raise ValueError("y is required for GAM.fit")
        if isinstance(self.n_splines, bool) or not isinstance(self.n_splines, (int, np.integer)):
            raise ValueError("n_splines must be an integer")
        if isinstance(self.degree, bool) or not isinstance(self.degree, (int, np.integer)):
            raise ValueError("degree must be an integer")
        if int(self.degree) < 0:
            raise ValueError("degree must be non-negative")
        if int(self.n_splines) <= int(self.degree) + 1:
            raise ValueError("n_splines must be greater than degree + 1")
        if isinstance(self.penalty_order, bool) or not isinstance(self.penalty_order, (int, np.integer)) or int(self.penalty_order) < 1:
            raise ValueError("penalty_order must be a positive integer")
        if self.lam is not None and (not np.isfinite(float(self.lam)) or float(self.lam) < 0):
            raise ValueError("lam must be finite and non-negative or None")
        if str(self.knot_method).lower() not in {"uniform", "quantile"}:
            raise ValueError("knot_method must be 'uniform' or 'quantile'")
        if not np.isfinite(float(self.gamma)) or float(self.gamma) <= 0:
            raise ValueError("gamma must be finite and positive")

        xp = self._get_xp()

        # Convert to arrays on the correct device
        # For torch backend, ensure arrays land on CUDA (not CPU)
        _ref = None
        if xp.__name__ == "torch":
            import torch
            _dev = getattr(self, 'device', None)
            if _dev is not None and hasattr(_dev, 'value') and _dev.value in ('cuda', 'torch'):
                _ref = torch.empty(0, device="cuda")
            elif torch.cuda.is_available():
                _ref = torch.empty(0, device="cuda")
        X = xp_asarray(X, dtype=xp.float64, xp=xp, ref_arr=_ref)
        if X.ndim == 1:
            X = X.reshape(-1, 1)
        if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
            raise ValueError("X must be a non-empty one- or two-dimensional array")
        y = xp_asarray(y, dtype=xp.float64, xp=xp, ref_arr=X).ravel()
        if int(y.shape[0]) != int(X.shape[0]):
            raise ValueError("X and y must have the same number of observations")
        if not bool(float(xp.all(xp.isfinite(X)))) or not bool(float(xp.all(xp.isfinite(y)))):
            raise ValueError("X and y must contain only finite values")

        n, p = X.shape
        for j in range(p):
            if float(xp.max(X[:, j]) - xp.min(X[:, j])) <= 0.0:
                raise ValueError(f"feature {j} is constant and cannot define a smooth term")
        self.n_features_ = p
        self.knots_ = []
        self._boundary_lo_ = []
        self._boundary_hi_ = []

        # Build basis matrix and penalty
        B, penalty = self._build_basis(X, xp)

        # Center spline basis columns (not intercept) so the intercept
        # captures the overall mean of y.  This makes the intercept
        # identifiable even though spline basis can represent constants.
        self._basis_mean_ = xp.mean(B[:, 1:], axis=0)
        B_centered = xp_copy(B)
        B_centered[:, 1:] = B[:, 1:] - self._basis_mean_

        # Select smoothing parameter
        if self.lam is None:
            # Auto-select via GCV
            best_lam, gcv_scores = select_lambda_gcv(
                B_centered, y, penalty, xp=xp, gamma=self.gamma
            )
            self.lam_ = best_lam
            self.gcv_score_ = float(xp.min(gcv_scores))
        else:
            self.lam_ = self.lam
            self.gcv_score_ = None

        # Fit the model with centered basis
        beta, edf = penalized_ls(B_centered, y, penalty, self.lam_, xp)

        # Store results
        self.coef_ = beta
        self.intercept_ = float(beta[0])
        self.edf_ = float(edf) if not isinstance(edf, float) else edf
        self._fitted = True

        # Store training data info for prediction
        self._xp = xp
        self._xp_asarray_ref_ = X  # device reference for xp_asarray

        return self

    def predict(self, X):
        """
        Predict using the fitted GAM model.

        Parameters
        ----------
        X : array-like, shape (n_samples, n_features)
            Input features.

        Returns
        -------
        y_pred : numpy.ndarray, shape (n_samples,)
            Host float64 predictions, including after GPU fitting. Training
            knots, boundaries, and basis centering are reused; extrapolation
            outside a training feature range is not reliable. Single
            multivariate query vectors of length ``n_features_`` are
            normalized to one row across NumPy, CuPy, and Torch.
        """
        self._check_is_fitted()

        # Re-resolve backend to handle device changes since fit()
        xp = self._get_xp()
        X = xp_asarray(X, dtype=xp.float64, xp=xp, ref_arr=self._xp_asarray_ref_)
        if X.ndim == 1:
            if self.n_features_ == 1:
                X = X.reshape(-1, 1)
            elif int(X.shape[0]) == self.n_features_:
                X = X.reshape(1, -1)
            else:
                raise ValueError("X shape is incompatible with fitted feature count")
        if X.ndim != 2:
            raise ValueError("X must be one- or two-dimensional")
        if not bool(float(xp.all(xp.isfinite(X)))):
            raise ValueError("X must contain only finite values")

        n, p = X.shape
        if p != self.n_features_:
            raise ValueError(
                f"X has {p} features, but model was fitted with {self.n_features_}"
            )

        # Build basis for prediction (use training boundaries to avoid
        # "knots must be strictly within boundary" errors on small batches)
        basis_blocks = []
        for j in range(p):
            x_col = X[:, j]
            knots_j = self.knots_[j]
            B_j = bspline_basis(
                x_col, knots_j, degree=self.degree, xp=xp,
                boundary_lo=self._boundary_lo_[j],
                boundary_hi=self._boundary_hi_[j],
            )
            basis_blocks.append(B_j)

        # Combine: [1, B_1, B_2, ..., B_p]
        intercept_col = xp_ones((n, 1), xp.float64, xp, X)
        B = xp.hstack([intercept_col] + basis_blocks)

        # Apply same centering as in fit
        B[:, 1:] = B[:, 1:] - self._basis_mean_

        # Predict
        y_pred = B @ self.coef_

        return _to_numpy(y_pred)

    def summary(self):
        """
        Print a summary of the fitted GAM model.

        Returns
        -------
        summary_dict : dict
            Dictionary containing model summary information.
        """
        self._check_is_fitted()

        summary_dict = {
            'n_features': self.n_features_,
            'n_splines_per_feature': self.n_splines,
            'spline_degree': self.degree,
            'penalty_order': self.penalty_order,
            'smoothing_parameter': self.lam_,
            'effective_df': self.edf_,
            'intercept': self.intercept_,
        }

        if self.gcv_score_ is not None:
            summary_dict['gcv_score'] = self.gcv_score_

        print("=" * 50)
        print("GAM Model Summary")
        print("=" * 50)
        print(f"Number of features: {self.n_features_}")
        print(f"B-splines per feature: {self.n_splines}")
        print(f"Spline degree: {self.degree}")
        print(f"Penalty order: {self.penalty_order}")
        print(f"Smoothing parameter (lambda): {self.lam_:.6g}")
        print(f"Effective degrees of freedom: {self.edf_:.2f}")
        print(f"Intercept: {self.intercept_:.6f}")
        if self.gcv_score_ is not None:
            print(f"GCV score: {self.gcv_score_:.6f}")
        print("=" * 50)

        return summary_dict

    def get_params(self, deep=True):
        """Get parameters for this estimator."""
        params = super().get_params(deep)
        params.update({
            'n_splines': self.n_splines,
            'degree': self.degree,
            'lam': self.lam,
            'penalty_order': self.penalty_order,
        })
        return params

    def set_params(self, **params):
        """Set parameters for this estimator."""
        for key, value in params.items():
            if key in ('n_splines', 'degree', 'lam', 'penalty_order'):
                setattr(self, key, value)
            else:
                super().set_params(**{key: value})
        return self
