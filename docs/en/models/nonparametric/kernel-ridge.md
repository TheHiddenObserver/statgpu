# Kernel Ridge Regression

> Language: English  
> Last updated: 2026-12-31  
> Switch: [Chinese](../../../cn/models/nonparametric/kernel-ridge.md)

## Predict a curved response from similarities

Use `KernelRidge` to predict a continuous response when nearby or otherwise
similar observations should have similar outcomes, but a straight-line model is
too restrictive. An RBF kernel lets the fitted response bend without specifying
every nonlinear feature or interaction yourself. The model learns weights that
combine similarities to training observations into a prediction, while `alpha`
penalizes the complexity of the fitted function. These weights are not slopes
for the original features.

Start with a [linear model](../regression/linear-regression.md) when linear effects suffice or
interpretable slopes matter. A [GAM](semiparametric.md) is often easier to
interpret when separate smooth feature effects add together. Exact kernel ridge
is useful when interactions matter and the dense training kernel fits in memory;
[Nystroem features](kernel-nystroem.md) provide a smaller approximate alternative.

<a id="theory"></a>

## From similarity to the fitted function

Let the training rows be $x_1,\ldots,x_n$, their responses be $y$, and the kernel
matrix be $K_{ij}=k(x_i,x_j)$. The default RBF kernel is

$$
k(x,z)=\exp\{-\gamma\lVert x-z\rVert_2^2\}.
$$

Larger `gamma` makes similarity decay over a shorter distance. Feature units
therefore matter: a feature with a much larger scale can dominate the distance.
For a positive-semidefinite kernel, fitting chooses a function from the family
specified by the kernel. This function space is called a reproducing kernel
Hilbert space (RKHS), written $\mathcal H$ below. The first term keeps predictions
close to observed responses; the second uses this space's norm to limit the
complexity of the fitted function:

$$
\min_{f\in\mathcal H}\sum_{i=1}^n(y_i-f(x_i))^2
    +\alpha\lVert f\rVert_{\mathcal H}^2.
$$

The fitted function has a representation $f(x)=\sum_i c_i k(x,x_i)$. Substitution
turns the function penalty into $c^\top Kc$, not a sum of squared weights, giving
the coefficient objective

$$
\min_c\ \lVert y-Kc\rVert_2^2+\alpha c^\top Kc.
$$

The loss is a **sum**, not an average. Penalizing $\lVert c\rVert^2$ instead
would give a different estimator. For symmetric $K$, the gradient is

$$
\nabla_c=2K(Kc-y)+2\alpha Kc
       =2K\{(K+\alpha I)c-y\}.
$$

For positive-definite $K$, setting this to zero gives

$$
(K+\alpha I)c=y.
$$

When $K$ is singular positive-semidefinite and $\alpha>0$, the same invertible
system selects one coefficient representation of the minimizing fitted function;
coefficients themselves need not be unique in the original objective. An
indefinite kernel does not have this convex RKHS interpretation. For several
response columns $Y$, the same system is solved with a matrix right-hand side;
the objective sums the squared losses and RKHS penalties over columns.

For $q$ new rows, predictions use the $q\times n$ query-to-training kernel:

$$
\hat y_{\mathrm{new}}=K(X_{\mathrm{new}},X_{\mathrm{train}})c.
$$

No separate intercept is fitted by this API. If you choose response centering,
learn the response mean only from training data, fit the centered responses, and
add that mean back to predictions. Repeat this process inside each training fold
when selecting settings.

<a id="example"></a>
<a id="kernel-cpu-workflow"></a>

## A complete training and held-out CPU example

This example runs independently. `X` has 240 rows and two continuous features;
`y` is one continuous response per row. We reserve 60 rows for final evaluation
and fix `alpha=1.0` and `gamma=0.7` before looking at them.
[KernelRidgeCV](kernel-ridge-cv.md) can choose `alpha` from training folds instead.

<!-- example: kernel-ridge-cpu -->
```python
import numpy as np
from statgpu.nonparametric.kernel_methods import KernelRidge
```

### Prepare and split the data

The response combines a sinusoidal effect and a quadratic effect, so a straight
line would miss its shape. Reserve test rows before choosing settings.

```python
rng = np.random.default_rng(42)
X = rng.uniform(-2, 2, size=(240, 2))
y = np.sin(1.7 * X[:, 0]) + 0.4 * X[:, 1] ** 2 + rng.normal(0, 0.1, 240)
indices = rng.permutation(len(X))
train, test = indices[:180], indices[180:]
X_train, X_test = X[train], X[test]
y_train, y_test = y[train], y[test]
```

### Fit the fixed-setting model

Fit only on the 180 training observations, then check that the learned weights
are finite.

```python
kr = KernelRidge(alpha=1.0, gamma=0.7, device="cpu").fit(X_train, y_train)
assert np.isfinite(kr.dual_coef_).all()
```

### Predict and evaluate

Apply the fitted model to test rows with the same feature order.

```python
fixed_prediction = kr.predict(X_test)
assert np.isfinite(fixed_prediction).all()
print("Prediction shape:", fixed_prediction.shape)
print("Fixed-alpha held-out R2:", kr.score(X_test, y_test))
print("Held-out MSE:", np.mean((y_test - fixed_prediction) ** 2))
```
<!-- example-end: kernel-ridge-cpu -->

The `(60,)` output contains one prediction for each held-out observation, in the
same response units as `y`. MSE is in squared response units; lower is better.
R-squared is 1 for perfect predictions, 0 for the held-out response-mean baseline,
and negative for predictions worse than that baseline. Multi-output `score`
uniformly averages the per-response R-squared values; constant responses use 1
for effectively exact predictions and 0 otherwise.

`dual_coef_` has shape `(180, 1)` here, even though predictions are flattened.
It weights training observations in kernel space. It cannot be interpreted as
the effect of increasing one input feature, and this module does not provide
coefficient-level standard errors, hypothesis tests, or confidence intervals.

### Check the defining equation on this small example

Continue with the CPU fit above. Forming another dense training kernel is useful
for a small diagnostic, but duplicates memory and is unnecessary for prediction.

<!-- example-requires: kernel-ridge-cpu -->
<!-- example: kernel-ridge-system-check -->
```python
from statgpu.nonparametric.kernel_methods import pairwise_kernels

K = pairwise_kernels(X_train, metric="rbf", gamma=0.7, xp=np)
np.testing.assert_allclose(
    (K + kr.alpha * np.eye(len(X_train))) @ kr.dual_coef_,
    y_train[:, None], rtol=1e-9, atol=1e-9,
)
```
<!-- example-end: kernel-ridge-system-check -->

## Choose the kernel and regularization together

For an RBF model, `gamma` controls the distance over which observations are
similar, while `alpha` controls shrinkage for the summed-loss objective. The
default `gamma` is `1 / n_features`. Choose both within the training procedure;
the built-in CV class selects **only alpha**.

Use a finite, strictly positive `alpha` as a practical starting point. Zero is
accepted but is fragile with singular kernels. When comparing with an
averaged-loss formulation, first convert the penalty to the same scale.

Changing `kernel` changes the similarity definition. Polynomial kernels also
use `degree` and `coef0`; chi-squared (`"chi2"` / `"chi-squared"`) requires
nonnegative inputs and honors constructor `gamma` (default `1.0`, taking
precedence over `kernel_params={"gamma": value}` when non-`None`).

Learned scaling, imputation, or response centering must be fitted within each
training fold. Use an [external splitting loop](kernel-ridge-cv.md#fold-local-preprocessing)
when preprocessing must be learned, or when observations are grouped or
time-ordered. The [complete kernel API](../../reference/kernel-methods-api.md) lists
every constructor argument, public method, fitted attribute, kernel function,
and backend boundary.

<a id="numerical-precautions"></a>

## Numerical and practical precautions

`KernelRidge` solves the regularized system directly. If linear algebra raises,
it retries with increasing diagonal jitter. A stabilized result need not solve
the original displayed system exactly. Prefer a positive, well-scaled `alpha`;
when checking against scikit-learn or the linear system, align the kernel,
regularization, data, `sample_weight`, and summed-loss objective.

`fit(X, y, sample_weight=None)` supports nonnegative finite observation weights
with positive sum under the summed-loss objective
$\sum_i w_i (y_i - f(x_i))^2 + \alpha \lVert f\rVert_{\mathcal{H}}^2$. Zero-weight
rows are excluded from the linear system and receive zero dual coefficients, and
scaling all weights by $s > 0$ is equivalent to replacing $\alpha$ with $\alpha / s$.

Finite training data does not guarantee a finite computed kernel. Polynomial
kernels can overflow, and invalid controls such as NaN `gamma` can produce a
returned estimator with nonfinite coefficients or predictions. Check applicable
controls, learned arrays, and outputs, as in the example; discard nonfinite fits
and fit a fresh model after revising scaling or kernel settings. Increasing
`alpha` cannot repair an already overflowed kernel. Finiteness alone does not
establish good conditioning or predictive quality.

RBF squared-distance arithmetic can lose nearby differences when coordinates
have a large common offset, for example near `1e9`. Subtract the same
training-derived offset from training and query features. This preserves the
intended RBF similarities; it is not a general preprocessing rule for every
kernel, especially chi-squared. Fit any learned preprocessing inside CV folds.

Keep feature order and count consistent at prediction. A one-dimensional `X`
means multiple rows of one feature, not one multivariate query; represent one
multivariate query as a two-dimensional row. Refit after changing parameters.
Do not repeatedly use the held-out score to choose settings.

## Computation and devices

Exact fitting stores an $n\times n$ kernel, giving quadratic memory use and a
cubic worst-case direct solve. Kernel construction and solving run on the
selected backend. Explicit unavailable `"cuda"` or `"torch"` requests raise;
`"auto"` requests automatic selection. Small examples can be faster on CPU
because transfer, launch, and synchronization overheads matter.

The [CuPy and Torch CUDA examples](kernel-ridge-cv.md#gpu-examples) extend the
CPU cross-validation workflow to GPU fitting. CPU checks do not establish GPU
accuracy or speed. KernelPCA and Nystroem have different execution and
output-placement boundaries, described in their tutorials and the
[device guide](../../guides/device-and-memory.md#current-smoothing-and-spline-exceptions).

## Further reading

- [Select alpha with KernelRidgeCV](kernel-ridge-cv.md)
- [Nystroem features for a smaller representation](kernel-nystroem.md)
- [Kernel-methods overview](kernel-methods.md) and [complete API](../../reference/kernel-methods-api.md)
- Shawe-Taylor, J., & Cristianini, N. (2004). *Kernel Methods for Pattern Analysis*.
