# Solver Algorithms

> Language: English  
> Last updated: 2026-12-29  
> This page: Algorithm reference  
> Switch: [Chinese](../../cn/guides/solver-algorithms.md)

## Overview

statgpu provides first-order, second-order, proximal, and closed-form solvers. For most model fits, start with `solver="auto"`. Use this reference to understand the update rules, stopping criteria, backend support, and limitations of each algorithm.

Three rules are useful when reading this page:

1. Backend support does not imply that every loss/penalty/weight combination is supported.
2. `sample_weight` does not change an explicitly requested solver. If the requested weighted combination is unsupported, fitting raises an error.
3. Weight support is route-specific. In particular, non-uniform direct L-BFGS weights are available only for loss implementations that explicitly support weighted value and gradient evaluation; this capability does not automatically extend to every `LossBase` implementation.

For model-level dispatch, see [Solver × Penalty Compatibility Matrix](solver-penalty-matrix.md).

## Solver summary

| Solver | Best for | Backend support |
|--------|----------|:---:|
| Proximal IRLS-CD | quantile + SCAD/MCP | NumPy, CuPy, Torch |
| Group Proximal IRLS-LLA | automatic quantile + Group SCAD/MCP | NumPy, CuPy, Torch |
| Proximal Newton | smooth loss + L2/no penalty; non-smooth requests use FISTA | NumPy, CuPy, Torch |
| FISTA | proximal-gradient routes; supported Quantile first-order routes | NumPy, CuPy, Torch |
| FISTA-BB | GLM + sparse penalties | NumPy, CuPy, Torch |
| FISTA-LLA | non-convex penalties via continuation/LLA | NumPy, CuPy, Torch |
| IRLS | losses with an IRLS implementation | NumPy, CuPy, Torch |
| Newton | smooth losses with Hessian support | NumPy, CuPy, Torch |
| L-BFGS | smooth losses, moderate dimensions | NumPy, CuPy, Torch |
| L-BFGS-B | box-constrained smooth problems | NumPy, CuPy, Torch |
| ADMM | separable/proximal formulations | NumPy, CuPy, Torch |
| `exact` | squared error + L2 closed-form path | NumPy, CuPy, Torch |

The backend column describes numerical implementation capability only; the model, loss, penalty, and weights can further narrow the valid combinations. For estimator selection, start with the [compatibility matrix](solver-penalty-matrix.md). The [Quantile solver scope](#quantile-solver-scope) explains its non-smooth loss and the differences between low-level calls and model interfaces.

---

## 1. Proximal IRLS-CD

**File**: `statgpu/solvers/_proximal_irls_quantile.py`

**Use case**: Quantile regression with SCAD/MCP penalties. It combines an epsilon-stabilized IRLS weighted quadratic approximation to the pinball loss with local linear approximation (LLA) for the non-convex penalty.

### Algorithm

For each continuation value of `alpha`:

1. **LLA outer loop.** Compute the local penalty derivative

   $$
   d_j=P'(|\beta_j|),
   $$

   with threshold

   $$
   t_j=n\,d_j.
   $$

2. **IRLS-CD inner loop.** With residuals

   $$
   r_i=y_i-x_i^\top\beta,
   $$

   define

   $$
   q_i=\begin{cases}
   \tau, & r_i\ge 0,\\
   1-\tau, & r_i<0,
   \end{cases}
   \qquad
   w_i^{\mathrm{IRLS}}=\frac{q_i}{\max(|r_i|,\varepsilon)}.
   $$

   If analytic `sample_weight=s` is supplied, statgpu first normalizes it to

   $$
   \tilde s_i=\frac{n s_i}{\sum_j s_j},
   $$

   then uses

   $$
   w_i=\tilde s_i\,w_i^{\mathrm{IRLS}}.
   $$

   These sign-dependent weights define a local weighted quadratic approximation, not a global majorizer of the original pinball loss. For example, with $\tau=0.9$, $r_0=-1$, and $\varepsilon<1$, the weight is $0.1$. The quadratic $Q(r)=0.05r^2+0.05$ matches the value and derivative of $\rho_{0.9}$ at $r_0$, but $Q(1)=0.1<\rho_{0.9}(1)=0.9$. The epsilon floor is inactive at both residuals. Thus these updates do not establish global majorization-minimization (MM) monotonicity for the original pinball objective.

3. **Parallel diagonal approximation.** Let $W=\operatorname{diag}(w)$. The implementation computes

   $$
   g=X^\top W(y-X\beta),
   \qquad
   h=\operatorname{diag}(X^\top W X),
   $$

   then

   $$
   u=g+h\odot\beta,
   $$

   and updates all coordinates in parallel:

   $$
   \beta_j^{\mathrm{new}}=\frac{S(u_j,t_j)}{h_j},
   $$

   where

   $$
   S(u,t)=\operatorname{sign}(u)\max(|u|-t,0).
   $$

   This is a Jacobi-style parallel diagonal approximation rather than a cyclic coordinate-descent sweep. Its diagonal matrix need not majorize the full weighted Gram matrix: if $X^\top W X=\begin{pmatrix}1&0.9\\0.9&1\end{pmatrix}$, then $\operatorname{diag}(h)-X^\top W X$ has eigenvalues $-0.9$ and $0.9$, so it is not positive semidefinite.

4. **Intercept and a flat LLA surrogate.** Quantile loss is not quadratic, so an intercept cannot be eliminated by mean-centering $X$ and $y$. When `fit_intercept=True`, the numerical design is augmented with a column of ones and the intercept is optimized as an ordinary coordinate of the pinball objective, with its local penalty threshold fixed at zero.

   If every feature-side LLA derivative is exactly zero,

   $$
   d_1=\cdots=d_p=0,
   $$

   then the current SCAD/MCP surrogate has no active penalty and reduces to ordinary weighted quantile regression. In that degenerate case, the solver solves the surrogate with the full `QuantileLoss.irls()` WLS update rather than continuing the diagonal Jacobi approximation. The flat-surrogate IRLS tolerance is

   $$
   \min(\texttt{tol},10^{-8}),
   $$

   matching the Quantile IRLS precision convention. If any $d_j>0$, the ordinary Proximal IRLS-CD inner loop above remains in force.

5. **Convergence.** On genuinely penalized Proximal IRLS-CD steps the inner loop checks

   $$
   \|\beta^{\mathrm{new}}-\beta\|_\infty<\texttt{tol},
   $$

   while a fully flat surrogate uses the Quantile IRLS $\ell_2$ parameter-change criterion. The LLA outer loop checks

   $$
   \|\beta-\beta_{\mathrm{before\,LLA}}\|_\infty<\texttt{lla\_tol}.
   $$

### Continuation and defaults

- continuation path: `lambda_max` to target `alpha`;
- `max_lla_per_step=2`;
- `lla_tol=1e-6`;
- `tol=1e-6`.

### Backend implementation

- NumPy: NumPy matrix operations;
- CuPy: CuPy matrix operations and available GPU kernels;
- Torch: device-native tensor operations.

---

## 2. Proximal Newton

**File**: `statgpu/solvers/_proximal_newton.py`

**Use case**: Smooth losses with L2/no penalty, where an ordinary Newton system is well defined.

For a genuinely non-smooth composite objective

$$
F(\beta)=\ell(\beta)+P(\beta),
$$

a Hessian-metric Proximal Newton step solves a subproblem of the form

$$
\Delta_k
=\arg\min_{\Delta}
\left\{
\nabla\ell(\beta_k)^\top\Delta
+\frac12\Delta^\top H_k\Delta
+P(\beta_k+\Delta)
\right\}.
$$

Applying an ordinary Euclidean prox to a Newton step would optimize a different composite objective. The implementation therefore executes Newton only on L2/no-penalty smooth routes. For supported smooth losses with a non-smooth penalty, it emits a warning and uses FISTA; a Hessian-metric proximal subproblem is not available.

### Full smooth objective

This route uses

$$
F(\beta)=L(\beta)+P(\beta).
$$

When the loss supports analytic `sample_weight=w`, the data-fit term uses the same normalized weighted objective throughout:

$$
L(\beta)
=\frac{1}{s}\sum_{i=1}^n w_i\,\ell_i(\eta_i),
\qquad
\eta_i=x_i^\top\beta,
\qquad
s=\sum_i w_i.
$$

The unweighted case is $w_i=1$ and $s=n$. For losses admitting per-observation score and curvature terms,

$$
\psi_i(\beta)
=\frac{\partial\ell_i}{\partial\eta_i},
\qquad
h_i(\beta)
=\frac{\partial^2\ell_i}{\partial\eta_i^2},
$$

so

$$
\nabla L(\beta)
=\frac{X^\top\!\left(w\odot\psi(\beta)\right)}{s},
$$

$$
\nabla^2L(\beta)
=\frac{X^\top\operatorname{diag}\!\left(w\odot h(\beta)\right)X}{s}.
$$

<a id="loss-provided-curvature"></a>

These equations describe the true derivatives, wherever they exist. The numerical solver instead uses the curvature matrix $B_k$ returned by the loss object's `hessian()` or `fused_gradient_and_hessian()`. When that interface returns the exact loss Hessian, $B_k=\nabla^2L(\beta_k)$; structured losses can supply it without a per-observation decomposition. Bisquare returns a stabilized approximation: for $t_i=(y_i-x_i^\top\beta_k)/c$ inside the threshold, it replaces $(1-t_i^2)(1-5t_i^2)$ by its nonnegative part. Negative curvature is therefore clipped to zero before the Newton solver adds its own stabilization. This matrix is not the true Bisquare Hessian and is not, by itself, an inference covariance estimate.

The current Newton route accepts only L2 or no penalty. The L2 convention is

$$
P(\beta)=\frac{\alpha}{2}\|\beta\|_2^2,
\qquad
\nabla P(\beta)=\alpha\beta,
\qquad
\nabla^2P(\beta)=\alpha I.
$$

The true L2 objective Hessian is $\nabla^2F(\beta_k)=\nabla^2L(\beta_k)+\alpha I$. The numerical L2 route forms

$$
g_k
=\nabla F(\beta_k)
=\nabla L(\beta_k)+\alpha\beta_k,
$$

$$
H_k=B_k+\alpha I.
$$

Set $\alpha=0$ for the no-penalty route.

### Stabilized Newton system

The implementation first symmetrizes the supplied curvature matrix,

$$
\bar H_k
=\frac12\left(H_k+H_k^\top\right),
$$

then adds the fixed numerical ridge

$$
\widetilde H_k
=\bar H_k+10^{-10}I.
$$

If

$$
\|g_k\|_2\le\texttt{tol},
$$

optimization stops. Otherwise the solver computes $d_k$ from

$$
\widetilde H_k d_k=g_k.
$$

The implementation uses a subtract-direction convention, so trial points are

$$
\beta_k(t)=\beta_k-t d_k.
$$

If the linear system is recognized as genuinely singular or ill-conditioned, Proximal Newton does **not** call least squares; it falls back to steepest descent,

$$
d_k=g_k.
$$

Define the descent quantity

$$
q_k=g_k^\top d_k.
$$

Because the candidate is $\beta_k-t d_k$, a valid descent direction requires

$$
q_k>0.
$$

If $q_k$ is non-finite or non-positive, the solver again uses

$$
d_k=g_k,
\qquad
q_k=\|g_k\|_2^2.
$$

### Armijo backtracking

The line search starts from

$$
t_0=1
$$

and halves after each failure, so the $m$-th trial step is

$$
t_m=2^{-m},
\qquad m=0,1,\ldots,24.
$$

The first candidate satisfying the full-composite-objective Armijo condition is accepted:

$$
F(\beta_k-t_m d_k)
\le
F(\beta_k)-10^{-4}t_m q_k.
$$

The accepted update is

$$
\beta_{k+1}=\beta_k-t_m d_k.
$$

Here $F=L+P$ includes the L2 penalty value both at the current point and at every trial point. Because the L2 gradient and curvature are already included in $g_k$ and $H_k$, the trial point does **not** apply an additional Euclidean proximal operator; doing so would count the same L2 penalty twice.

If all 25 candidate step sizes fail, the solver restores

$$
\beta_{k+1}=\beta_k,
$$

emits a line-search warning, and stops. Recognized numerical-domain failures at a trial point reject that candidate and continue backtracking; device, input-contract, and other non-numerical trial errors remain visible to the caller.

### Initialization, defaults, and backend

If `init_coef` is omitted,

$$
\beta_0=0.
$$

Defaults are:

- `max_iter=50`;
- `tol=1e-6`;
- supported NumPy/CuPy/Torch routes use the corresponding native linear algebra.

Thus the L2/no-penalty path named `proximal_newton_solver` is numerically a **damped Newton method with stabilized loss-provided curvature and Armijo backtracking**. The genuinely non-smooth Hessian-metric Proximal-Newton subproblem is not implemented; non-smooth penalties delegate to FISTA before these Newton iterations begin.

---

## 3. FISTA (Fast Iterative Shrinkage-Thresholding Algorithm)

**File**: `statgpu/solvers/_fista.py`

**Classical use case**: Composite objectives

$$
F(\beta)=f(\beta)+P(\beta),
$$

with smooth $f$ and a penalty $P$ that has a proximal operator. This is the textbook FISTA setting.

statgpu also supports ordinary FISTA for Quantile regression. On these paths the same engine uses the check-loss subgradient supplied by `QuantileLoss`; because check/pinball loss is non-smooth, this is an accelerated first-order proximal/subgradient method. The Beck-Teboulle smooth-composite convergence assumptions do not apply. For Quantile L2/no penalty, `solver="auto"` remains IRLS; only an explicit `solver="fista"` request selects this ordinary-FISTA path.

### Proximal-gradient update

Initialize

$$
\beta_0=y_0,\qquad t_0=1.
$$

For a classical smooth route, the momentum-point gradient is

$$
g_k=\nabla f(y_k).
$$

On a Quantile ordinary-FISTA path, the loss layer instead supplies a selected check-loss subgradient,

$$
g_k\in\partial f(y_k).
$$

For current Lipschitz constant $L_k$, use

$$
\gamma_k=\frac1{L_k},
$$

and take the proximal step

$$
\beta_{k+1}
=\operatorname{prox}_{\gamma_kP}
\left(y_k-\gamma_k g_k\right),
$$

where

$$
\operatorname{prox}_{\gamma P}(v)
=\arg\min_x\left\{\gamma P(x)+\frac12\|x-v\|_2^2\right\}.
$$

### Quadratic-majorization backtracking

On routes that backtrack, let

$$
\Delta_k=\beta_{k+1}-y_k.
$$

A trial step checks the smooth-route quadratic upper bound

$$
f(\beta_{k+1})
\le
f(y_k)+g_k^\top\Delta_k
+\frac{L_k}{2}\|\Delta_k\|_2^2+\varepsilon_{\rm slack}.
$$

If not,

$$
L_k\leftarrow1.5L_k,
\qquad
\gamma_k\leftarrow\frac1{L_k},
$$

and the proximal step is recomputed, for at most 20 backtracking attempts. If no trial satisfies the safeguard, the solver discards the unverified trial, stops with a `ConvergenceWarning`, and returns an already accepted iterate (the tracked best accepted iterate when one is available). Some supported GPU non-smooth paths use conservative fixed-step proximal updates rather than this backtracking procedure. The weighted objective and solver compatibility restrictions remain the same.

For the Quantile ordinary-FISTA path, this same check is used as a numerical step-size safeguard with the selected subgradient. It does not make the check loss smooth and does not supply the textbook smooth-FISTA convergence guarantee.

### Nesterov momentum

After accepting $\beta_{k+1}$,

$$
t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}2,
$$

$$
y_{k+1}=\beta_{k+1}
+\frac{t_k-1}{t_{k+1}}(\beta_{k+1}-\beta_k).
$$

A typical coefficient-change criterion is

$$
\|\beta_{k+1}-\beta_k\|_1<\texttt{tol}.
$$

On smooth objectives (a smooth loss combined with no penalty or an L2 penalty, including `SelectivePenalty` wrappers that leave the intercept unpenalized), the unreleased source also requires the proximal-gradient stationarity criterion

$$
L_k\|\beta_{k+1}-y_k\|_2<\texttt{tol}
$$

alongside $\|\beta_{k+1}-\beta_k\|_1<\texttt{tol}$, and disables objective-stability early stopping (which can otherwise stop smooth fits prematurely at $O(\sqrt{\texttt{tol}})$ parameter and inference error). Non-smooth penalties (such as L1, ElasticNet, SCAD, MCP, adaptive, and group penalties) and non-smooth losses (such as quantile check loss) keep the coefficient-change check together with the objective-stability fallback so that small oscillations at essentially unchanged objective value are not misclassified. Published `0.3.0` still applies the coefficient-change and objective-stability checks to smooth FISTA objectives as well.

### Weighted path

On paths that support analytic weights, if the per-observation score is $\psi_i$,

$$
g(\beta)
=\frac{X^\top(s\odot\psi)}{\sum_i s_i}.
$$

Weighted objective tracking and the weighted Lipschitz estimate use the same analytic-weight convention. A weighted FISTA implementation does not by itself imply that every model/loss combination supports weights. The Quantile ordinary-FISTA path, including explicitly selected L2/no-penalty FISTA, uses this normalized analytic-weight convention when the estimator supports `sample_weight`.

### Defaults

- default `max_iter=1000`;
- default `tol=1e-4`.

---

## 4. FISTA-BB (Barzilai-Borwein)

**File**: `statgpu/solvers/_fista_bb.py`

**Use case**: FISTA with local Barzilai-Borwein curvature estimates for step-size selection on supported sparse-penalty GLM routes. Quantile/check loss is excluded from both low-level and estimator FISTA-BB interfaces because its step-function subgradient does not provide the smooth gradient differences required by the BB curvature estimate.

### Lipschitz burn-in and BB curvature

Define the baseline step

$$
\gamma_L=\frac1L.
$$

During burn-in,

$$
\gamma_k=\gamma_L.
$$

After burn-in, define

$$
s_{k-1}=\beta_k-\beta_{k-1},
$$

$$
q_{k-1}=\nabla f(\beta_k)-\nabla f(\beta_{k-1}).
$$

When

$$
s_{k-1}^\top q_{k-1}>0
$$

and the curvature information is numerically valid, the implementation alternates

$$
\gamma_k^{\mathrm{BB1}}
=\frac{s_{k-1}^\top s_{k-1}}
{s_{k-1}^\top q_{k-1}},
$$

and

$$
\gamma_k^{\mathrm{BB2}}
=\frac{s_{k-1}^\top q_{k-1}}
{q_{k-1}^\top q_{k-1}}.
$$

The default bounds are

$$
\gamma_{\min}=10^{-3}\gamma_L,
\qquad
\gamma_{\max}=10^3\gamma_L,
$$

so the selected BB step is clipped as

$$
\gamma_k
\leftarrow
\min\{\gamma_{\max},\max(\gamma_k,\gamma_{\min})\}.
$$

If the curvature pair is invalid, the solver keeps an already-safe step instead of forcing a BB ratio.

### Proximal update and safeguard

At momentum point $y_k$,

$$
g_k=\nabla f(y_k),
$$

then

$$
v_k=y_k-\gamma_k g_k,
$$

$$
\beta_{k+1}=\operatorname{prox}_{\gamma_kP}(v_k).
$$

For non-quadratic GLMs the implementation periodically checks objective and coefficient-norm safeguards. If the trial is considered too aggressive, it applies

$$
\gamma_k\leftarrow\frac{\gamma_k}{2}
$$

and recomputes the same proximal step, up to 15 safeguard retries. This numerical safeguard does not change the proximal objective.

### Nesterov momentum and adaptive restart

On the standard Nesterov branch, the tentative momentum update is

$$
t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}2,
$$

$$
y_{k+1}=\beta_{k+1}
+\frac{t_k-1}{t_{k+1}}(\beta_{k+1}-\beta_k).
$$

With `use_restart=True`, this branch checks the following condition from the second iteration onward. Here $y_k$ is the old point where this iteration evaluated the gradient and started its proximal step, and $\beta_{k+1}$ is the final accepted point after any safeguard retries:

$$
\left(y_k-\beta_{k+1}\right)^\top
\left(\beta_{k+1}-\beta_k\right)>0.
$$

The newly extrapolated point is not used in this test. When the condition holds, momentum is reset before the next iteration:

$$
t_{k+1}=1,
\qquad
y_{k+1}=\beta_{k+1}.
$$

Convergence uses

$$
\|\beta_{k+1}-\beta_k\|_1<\texttt{tol}.
$$

Momentum burn-in and capped-momentum branches bypass this restart test. Inverse-Gaussian losses disable momentum; Poisson uses capped momentum, while Gamma and Tweedie use a burn-in followed by capped momentum. Smooth logistic L2/no-penalty requests are delegated to ordinary FISTA and do not enter this BB branch.

The current implementation uses a fixed Lipschitz step for quadratic losses and does not enable BB updates on those routes. BB updates are also disabled for SCAD, MCP, and their group variants because non-convex reweighting can change secant curvature abruptly.

---

## 5. FISTA-LLA

**File**: `statgpu/solvers/_fista_lla.py`

**Use case**: SCAD, MCP, and other routes that can be represented by a locally weighted convex penalty.

### Continuation path

Let

$$
\alpha^{(0)}>\alpha^{(1)}>\cdots>\alpha^{(M)}=\alpha_{\rm target}.
$$

At each $\alpha^{(m)}$, run an LLA outer loop. Let $\beta^{(r)}$ be the current LLA iterate.

### LLA weights

For scalar non-convex penalties,

$$
d_j^{(r)}
=P_{\alpha^{(m)}}'\!\left(|\beta_j^{(r)}|\right).
$$

For SCAD,

$$
d_j^{(r)}=
\begin{cases}
\alpha, & |\beta_j^{(r)}|\le\alpha,\\[3pt]
\dfrac{a\alpha-|\beta_j^{(r)}|}{a-1},
& \alpha<|\beta_j^{(r)}|\le a\alpha,\\[8pt]
0, & |\beta_j^{(r)}|>a\alpha,
\end{cases}
$$

while MCP uses

$$
d_j^{(r)}=
\begin{cases}
\alpha-\dfrac{|\beta_j^{(r)}|}{\gamma},
& |\beta_j^{(r)}|\le\gamma\alpha,\\[8pt]
0, & |\beta_j^{(r)}|>\gamma\alpha.
\end{cases}
$$

When an intercept is represented by an augmented GLM column, its LLA weight is fixed at zero, so it is not penalized.

<a id="convex-surrogate"></a>

### Weighted surrogate

Dropping constants independent of $\beta$, the $r$-th LLA subproblem is

$$
Q_r(\beta)
=f(\beta)+\sum_j d_j^{(r)}|\beta_j|.
$$

Thus the default inner problem is weighted L1. For group penalties, the corresponding surrogate is

$$
Q_r(\beta)
=f(\beta)+\sum_g D_g^{(r)}\|\beta_g\|_2,
$$

and the inner solve uses the matching weighted Group Lasso proximal operator. LLA replaces only the penalty and retains the original loss $f$. The full subproblem is convex when $f$ is convex, as with fixed-threshold Huber or Fair; with Bisquare, the loss and hence the full subproblem can remain nonconvex.

### FISTA inner solve

For fixed LLA weights $d^{(r)}$, let

$$
\gamma_k=\frac1{L_k},
\qquad
g_k=\nabla f(y_k).
$$

Compute

$$
v_k=y_k-\gamma_k g_k.
$$

For the default weighted-L1 surrogate,

$$
\beta_{k+1,j}
=S\!\left(v_{k,j},\gamma_k d_j^{(r)}\right),
$$

where

$$
S(v,t)=\operatorname{sign}(v)\max(|v|-t,0).
$$

Then update Nesterov momentum:

$$
t_{k+1}=\frac{1+\sqrt{1+4t_k^2}}2,
$$

$$
y_{k+1}
=\beta_{k+1}
+\frac{t_k-1}{t_{k+1}}(\beta_{k+1}-\beta_k).
$$

The typical inner stopping rule is

$$
\|\beta_{k+1}-\beta_k\|_1<\texttt{tol}.
$$

For non-quadratic losses, the step scale can be updated during optimization; each proximal step uses the current estimate through $\gamma_k=1/L_k$.

For unweighted squared error, the gradient also has the algebraically equivalent form

$$
g_k=\frac{X^\top Xy_k-X^\top y}{n}.
$$

Reusing the products $X^\top X$ and $X^\top y$ can reduce repeated work without changing that objective.

### LLA outer-loop convergence

After the inner solve produces $\beta^{(r+1)}$, stop the current LLA problem when

$$
\|\beta^{(r+1)}-\beta^{(r)}\|_1
<\texttt{lla\_tol}.
$$

Otherwise recompute $d^{(r+1)}$ and solve the next weighted surrogate. The solution at the current continuation value seeds the next $\alpha$ value.

The generic composite route uses FISTA for the inner solve by default, including for Cox. A loss having a Hessian does not by itself make an ordinary Newton step suitable for a non-smooth penalty.

---

## 6. IRLS (Iteratively Reweighted Least Squares)

**Implementation**: `statgpu/glm_core/_irls.py`, plus loss-specific `irls()` methods for selected non-GLM losses.

### Quantile IRLS

The current `QuantileLoss.irls()` implementation uses iteratively reweighted least squares (IRLS). Starting from an initial coefficient vector (OLS when no explicit initialization is supplied), each iteration computes

$$
r_i=y_i-x_i^\top\beta
$$

and

$$
w_i^{\mathrm{IRLS}}
=\frac{\tau+(1-2\tau)\mathbf 1\{r_i<0\}}
{\max(|r_i|,\varepsilon)}.
$$

If analytic `sample_weight=s` is supplied, it is normalized to sum to $n$,

$$
\tilde s_i=\frac{n s_i}{\sum_j s_j},
$$

and the effective weight is

$$
w_i=\tilde s_i w_i^{\mathrm{IRLS}}.
$$

With $W=\operatorname{diag}(w)$, the unpenalized update solves

$$
(X^\top W X+\varepsilon I)\beta_{\mathrm{new}}=X^\top W y.
$$

For an L2 penalty, this path adds the corresponding diagonal ridge term. When `fit_intercept=True`, the intercept coordinate is excluded from the penalty. Convergence is checked with

$
\|\beta_{\mathrm{new}}-\beta\|_2<\texttt{tol}.
$

If the iteration budget is exhausted before this criterion is met, the solver
returns the final iterate and emits `ConvergenceWarning`. This warning identifies
a budget-limited result that has not met the convergence criterion.

### GLM IRLS

Let the link satisfy

$$
\eta=g(\mu),
\qquad
\mu=g^{-1}(\eta),
$$

with variance function $V(\mu)$. At iteration $k$,

$$
\eta_i^{(k)}=x_i^\top\beta_k,
\qquad
\mu_i^{(k)}=g^{-1}(\eta_i^{(k)}).
$$

The Fisher working weight is

$$
w_i^{\rm work}
=\frac1{V(\mu_i^{(k)})[g'(\mu_i^{(k)})]^2},
$$

and the working response is

$$
z_i^{(k)}
=\eta_i^{(k)}+
\left(y_i-\mu_i^{(k)}\right)g'(\mu_i^{(k)}).
$$

If analytic weights $s_i$ are supplied, the WLS weight becomes

$$
w_i^{(k)}=s_i\,w_i^{\rm work}.
$$

Thus analytic `sample_weight` and IRLS working weights are distinct objects: the former comes from the statistical objective, while the latter comes from the local GLM quadratic approximation.

Let

$$
W_k=\operatorname{diag}(w_1^{(k)},\ldots,w_n^{(k)}).
$$

With diagonal L2 penalty matrix $R$ and optional quadratic penalty matrix $\Omega$, the WLS candidate solves

$$
\left(X^\top W_kX+R+\Omega\right)\widetilde\beta_{k+1}
=X^\top W_k z^{(k)}.
$$

The linear solve falls back to least squares only for a genuine rank failure.

### IRLS objective backtracking

Define

$$
\Delta_k=\widetilde\beta_{k+1}-\beta_k.
$$

Starting from $t=1$, try

$$
\beta_k(t)=\beta_k+t\Delta_k.
$$

The implementation requires the registered GLM objective not to increase beyond a numerical tolerance:

$$
F(\beta_k(t))
\le
F(\beta_k)+\varepsilon_F,
$$

with

$$
\varepsilon_F
=\max\left(10^{-10}|F(\beta_k)|,10^{-6}\right).
$$

If the condition fails,

$$
t\leftarrow\frac t2,
$$

for at most 30 backtracking trials. If no candidate is accepted, the old coefficients are retained and line-search failure is reported.

### GLM IRLS convergence

Define the per-observation score in the linear-predictor coordinate as

$$
u_i
=\frac{\mu_i-y_i}
{V(\mu_i)g'(\mu_i)}.
$$

With analytic weights use $s_i u_i$ and

$$
n_{\rm eff}=\sum_i s_i;
$$

without weights, $n_{\rm eff}=n$. The normalized data-fit score is

$$
g_f=\frac{X^\top u}{n_{\rm eff}},
$$

plus the corresponding L2/quadratic-penalty gradient. The convergence criterion is

$$
\|g_f\|_2<\texttt{tol},
$$

rather than relying only on a potentially tiny parameter change caused by a truncated line search.

---

## 7. Newton-Raphson

**File**: `statgpu/solvers/_newton.py`

**Use case**: Smooth losses with L2/no penalty and Hessian support.

### Newton system

Let

$$
F(\beta)=\ell(\beta)+P(\beta).
$$

At iteration $k$ compute

$$
g_k=\nabla F(\beta_k),
\qquad
H_k=B_k+\nabla^2P(\beta_k).
$$

Here $B_k$ is the [loss-provided curvature](#loss-provided-curvature). Thus $H_k=\nabla^2F(\beta_k)$ only when the loss supplies its exact Hessian; Bisquare instead supplies a negative-curvature-clipped approximation. The implementation stabilizes this system with

$$
\widetilde H_k
=\frac12(H_k+H_k^\top)+10^{-10}I
$$

and solves

$$
\widetilde H_k d_k=g_k.
$$

Trial points use

$$
\beta_k(t)=\beta_k-t d_k.
$$

Unlike the Proximal Newton implementation, an ordinary Newton linear solve that encounters a genuine rank failure falls back to the least-squares solution

$$
d_k=\widetilde H_k^{+}g_k,
$$

where $\widetilde H_k^{+}$ denotes the generalized-inverse solution produced by `lstsq`.

If

$$
g_k^\top d_k\le0
$$

or the inner product is non-finite, the direction is replaced by steepest descent,

$$
d_k=g_k.
$$

The gradient stopping rule is

$$
\|g_k\|_2\le\texttt{tol}.
$$

For losses declaring a constant Hessian, that Hessian is computed once and reused.

### Armijo backtracking

Starting at $t=1$, accept the first candidate satisfying

$$
F(\beta_k-t d_k)
\le
F(\beta_k)-10^{-4}t\,g_k^\top d_k.
$$

If it fails,

$$
t\leftarrow\frac t2,
$$

for at most 20 trials. If no candidate satisfies Armijo, the solver accepts no unverified tiny step; it retains $\beta_k$ and reports line-search failure.

### Analytic `sample_weight`

For routes exposing weighted curvature, Newton uses the same normalized weighted objective for value, gradient, Hessian, and every Armijo trial:

$$
F(\beta)
=\frac{\sum_i w_i\ell_i(\beta)}{\sum_i w_i}+P(\beta).
$$

Multiplying all active weights by one positive constant therefore leaves the optimum unchanged. Uniform/effectively-uniform weights use the unweighted numerical path.

---

## 8. L-BFGS / L-BFGS-B

**Files**: `statgpu/solvers/_lbfgs.py`, `statgpu/solvers/_lbfgs_b.py`

**Use case**: Limited-memory quasi-Newton optimization is intended for smooth objectives, plus a projected box-constrained variant. The direct low-level `lbfgs_solver(QuantileLoss, ...)` call accepts omitted or uniform weights; this does not make estimator/CV `solver="lbfgs"` supported for Quantile and does not enable genuine non-uniform Quantile weights.

### L-BFGS curvature history

Let

$$
g_k=\nabla F(\beta_k).
$$

After accepting the next iterate define

$$
s_k=\beta_{k+1}-\beta_k,
\qquad
y_k=g_{k+1}-g_k.
$$

A curvature pair is stored only when

$$
y_k^\top s_k>10^{-12},
$$

with

$$
\rho_k=\frac1{y_k^\top s_k}.
$$

The default history size is

$$
m=10.
$$

Older pairs are discarded once the history exceeds $m$.

### Two-loop recursion

Start from

$$
q=g_k.
$$

Traverse history from newest to oldest:

$$
\alpha_i=\rho_i s_i^\top q,
\qquad
q\leftarrow q-\alpha_i y_i.
$$

If history is non-empty, scale the initial inverse-Hessian approximation by

$$
\gamma_k
=\frac{s_{k-1}^\top y_{k-1}}
{y_{k-1}^\top y_{k-1}},
$$

otherwise take $\gamma_k=1$. Set

$$
r=\gamma_k q.
$$

Traverse history from oldest to newest:

$$
\beta_i^{\rm loop}=\rho_i y_i^\top r,
$$

$$
r\leftarrow r+s_i
\left(\alpha_i-\beta_i^{\rm loop}\right).
$$

The search direction is

$$
p_k=-r.
$$

If

$$
g_k^\top p_k\ge0,
$$

fall back to

$$
p_k=-g_k.
$$

### L-BFGS Armijo line search

For an unconstrained loss, the line search starts from $t=1$ and accepts the first trial satisfying

$$
F(\beta_k+t p_k)
\le
F(\beta_k)+10^{-4}t\,g_k^\top p_k.
$$

On failure,

$$
t\leftarrow\frac t2,
$$

for at most 25 backtracking trials.

When the exact Armijo decrease is below the floating-point resolution of the complete objective, the implementation uses one bounded roundoff rule. Let

$$
\varepsilon_F
=64\,\varepsilon_{\mathrm{dtype}(F)}
\max\{1,|F(\beta_k)|\},
$$

where $\varepsilon_{\mathrm{dtype}(F)}$ is machine epsilon for the scalar dtype in which the complete objective $F=L+P$ was evaluated. A candidate that failed the exact Armijo test can still be accepted only if all three conditions hold:

$$
-10^{-4}t\,g_k^\top p_k\le\varepsilon_F,
$$

$$
t\,\|p_k\|_2\le\texttt{tol},
$$

and

$$
F(\beta_k+t p_k)\le F(\beta_k)+\varepsilon_F.
$$

Thus this rule is not a general Armijo relaxation: both the requested objective decrease and the actual parameter displacement must already be below their documented numerical resolutions, and the trial may not increase the complete objective beyond the same roundoff scale. If neither exact Armijo nor this bounded roundoff rule accepts any of the 25 trials, the unconstrained route emits a line-search warning and stops without accepting the last trial point.

A loss may additionally expose a smooth-domain cap for the finalized additive direction. Let

$$
t_{\max,k}>0
$$

be the largest certified scalar step returned for $p_k$. The first Armijo trial then uses

$$
t_0=\min\{1,t_{\max,k}\}.
$$

Before searching, the domain-aware route checks the largest admissible parameter displacement. If

$$
t_{\max,k}\,\|p_k\|_2\le\texttt{tol}
\qquad\text{while}\qquad
\|g_k\|_2>\texttt{tol},
$$

optimization is **domain-pinned**, not converged, and the solver raises an error.

If the quasi-Newton direction exhausts all 25 Armijo trials inside the admissible domain, L-BFGS discards that direction for the recovery attempt and retries with steepest descent,

$$
p_k^{\rm sd}=-g_k,
$$

using a freshly recomputed domain cap $t_{\max,k}^{\rm sd}$. If the second, steepest-descent Armijo search also exhausts its 25 trials before gradient convergence, the domain-aware route raises a loss-domain error instead of publishing the current point as a successful fit.

After an accepted step, recompute $g_{k+1}$ and update the curvature history. By default, the ordinary unconstrained route may stop when either

$$
\|g_k\|_2<\texttt{tol}
$$

or

$$
\|s_k\|_2<\texttt{tol}.
$$

For a domain-capped route, however, a small accepted $\|s_k\|_2$ is not by itself evidence of convergence. The route terminates successfully only when the gradient criterion is satisfied; otherwise it continues until a material step is found or the domain is reported as pinned/failing.

Standalone `LogisticRegression(solver="lbfgs")` also requires gradient convergence, even though its objective has no domain cap. It reports `converged_=True` only when the final scaled-objective gradient norm is below `tol` and no line-search failure occurred; a small accepted step alone is insufficient. This applies to `LogisticRegressionCV` candidate fits and the final refit as well. See the [classifier's objective and stopping rules](../models/regression/logistic-regression.md#solver-choice-and-convergence) for the scaling and comparison with IRLS.

### L-BFGS-B: projected box-constrained variant

The current `lbfgs_b_solver` is a projected-gradient L-BFGS-B route, not the full generalized-Cauchy-point/subspace-minimization algorithm. For box constraints

$$
\ell_j\le\beta_j\le u_j,
$$

define

$$
\Pi_{[\ell,u]}(v)_j
=\min\{u_j,\max(\ell_j,v_j)\}.
$$

At an active bound, the projected gradient is zeroed when the gradient points outside the box:

$$
\bar g_j=\begin{cases}
0,& \beta_j\le\ell_j\ \text{and}\ g_j>0,\\
0,& \beta_j\ge u_j\ \text{and}\ g_j<0,\\
g_j,& \text{otherwise}.
\end{cases}
$$

The two-loop direction likewise has components removed when they would immediately leave the feasible box. Line-search candidates are

$$
\beta_k(t)
=\Pi_{[\ell,u]}\left(\beta_k+t p_k\right),
$$

with the same Armijo condition. Convergence uses

$$
\|\bar g_k\|_2<\texttt{tol}.
$$

`lbfgs_b_solver` currently accepts only omitted or uniform `sample_weight`; the non-uniform GLM weighting capability of ordinary `lbfgs_solver` should not be inferred for L-BFGS-B.

### Analytic `sample_weight` for L-BFGS

Non-uniform direct L-BFGS weights are loss-level opt-in:

| Direct L-BFGS route | Non-uniform `sample_weight` |
|---|---|
| `GLMLoss` with weighted objective support | ✅ Supported |
| Standalone `LogisticRegression` / `LogisticRegressionCV` | ✅ Supported with the classifier's summed-loss inverse-C objective |
| Generic robust / Cox `LossBase` consumers | ❌ Not implied by unweighted support |
| Quantile | ❌ Non-uniform weights raise an error; omitted/uniform direct compatibility is retained |

For shared GLM losses that support non-uniform analytic weights, the initial gradient, current objective, every line-search candidate, and accepted-point gradient use the same normalized objective

$$
F(\beta)
=\frac{\sum_i w_i\ell_i(\beta)}{\sum_i w_i}+P(\beta).
$$

Before smooth-solver evaluation, finite non-negative analytic weights with positive mass are normalized by a positive common scale on the executed backend. Consequently, representable global positive rescaling does not change the normalized objective merely because the raw input-dtype sum would overflow. Uniform/effectively-uniform weights use the unweighted numerical path, including in direct low-level Quantile calls. Estimator/CV Quantile `solver="lbfgs"` remains unsupported.

The standalone logistic classifier instead preserves `sum(w_i * loss_i) + ||coef||**2/(2*C)` for positive C and excludes the intercept from the penalty. Its L-BFGS fit divides the entire expression by `sum(sample_weight)` (or n without weights), including the penalty. This numerical scaling leaves its summed-loss optimum unchanged; multiplying all user weights by a constant can still change the effective regularization. Direct-fit `C=0` removes the penalty. Do not transfer the shared GLM's weight-rescaling invariance or alpha convention to this classifier.

---

## 9. ADMM (Alternating Direction Method of Multipliers)

**File**: `statgpu/solvers/_admm.py`

Rewrite

$$
\min_w f(w)+P(w)
$$

as the consensus problem

$$
\min_{w,z} f(w)+P(z)
\quad\text{s.t.}\quad w=z.
$$

With scaled dual variable $u$, the augmented Lagrangian can be written

$$
\mathcal L_\rho(w,z,u)
=f(w)+P(z)
+\frac\rho2\|w-z+u\|_2^2
-\frac\rho2\|u\|_2^2.
$$

### Outer updates

At outer iteration $k$,

$$
w^{k+1}
=\arg\min_w
\left\{
f(w)+\frac\rho2\|w-z^k+u^k\|_2^2
\right\},
$$

$$
z^{k+1}
=\operatorname{prox}_{P/\rho}(w^{k+1}+u^k),
$$

$$
u^{k+1}=u^k+w^{k+1}-z^{k+1}.
$$

### $w$-subproblem: squared-error Cholesky path

For squared error, a direct solution can reuse a Cholesky factorization of

$$
A=\frac{X^\top X}{n}+\rho I,
$$

then solve at each outer iteration

$$
Aw^{k+1}
=\frac{X^\top y}{n}+\rho(z^k-u^k).
$$

The solver selects the direct or iterative strategy automatically. When it uses the direct factorization, $\rho$ stays fixed even if `adaptive_rho=True`.

### $w$-subproblem: Nesterov accelerated-gradient path

General GLMs use an inner accelerated-gradient solve. At inner momentum point $v_j$,

$$
g_j
=\nabla f(v_j)+\rho(v_j-z^k+u^k).
$$

The step size is

$$
\gamma=\frac1{L_f+\rho+10^{-8}},
$$

and

$$
w_{j+1}=v_j-\gamma g_j.
$$

Then

$$
t_{j+1}=\frac{1+\sqrt{1+4t_j^2}}2,
$$

$$
v_{j+1}
=w_{j+1}
+\frac{t_j-1}{t_{j+1}}(w_{j+1}-w_j).
$$

The inner loop may stop early when

$$
\|w_{j+1}-w_j\|_1
<\texttt{cg\_tol}\times p.
$$

The parameters `cg_max_iter` and `cg_tol` control this Nesterov accelerated-gradient inner solve, despite the `cg` prefix; the non-Cholesky path does not use conjugate gradient. Quantile/check loss is excluded from this shared ADMM route because its step-function subgradient does not satisfy the smooth-gradient assumptions of this inner solve.

### Primal/dual residuals and adaptive $\rho$

Define

$$
r_{\rm p}^{k+1}=\|w^{k+1}-z^{k+1}\|_2,
$$

$$
r_{\rm d}^{k+1}=\rho\|z^{k+1}-z^k\|_2.
$$

With `adaptive_rho=True`,

$$
\rho\leftarrow
\begin{cases}
\min(2\rho,10^4),& r_{\rm p}>10r_{\rm d},\\
\max(\rho/2,10^{-4}),& r_{\rm d}>10r_{\rm p},\\
\rho,& \text{otherwise}.
\end{cases}
$$

After changing $\rho$, the inner step is recomputed as $\gamma=1/(L_f+\rho+10^{-8})$. Outer convergence requires

$$
r_{\rm p}<\texttt{tol}
\qquad\text{and}\qquad
r_{\rm d}<\texttt{tol}.
$$

The solver returns $z$, since $z$ is always the variable after applying the penalty proximal operator. The shared `admm_solver` currently accepts only omitted or uniform `sample_weight` on losses for which ADMM is supported; Quantile requests are rejected before this weighting rule is reached.

---

## 10. `exact` (closed-form path)

**File**: `statgpu/linear_model/penalized/_fit_mixin.py`

**Use case**: Squared-error + L2 rows where solver dispatch selects the closed-form/eigendecomposition path, based on systems of the form

$$
\left(\frac{X^\top X}{n}+\alpha I\right)\beta
=\frac{X^\top y}{n},
$$

with estimator-specific intercept treatment applied separately.

---

## Solver dispatch

For shared `PenalizedGLM` (`PenalizedGeneralizedLinearModel`) direct fits, `solver="auto"` follows the model-level compatibility table. Ordinary `GLM`/`GeneralizedLinearModel` uses its own dispatch (including IRLS for smooth unpenalized automatic fits); dedicated wrappers such as `LogisticRegression` also follow their own model pages. Public `none` / `null` is canonicalized to `L2(alpha=0)` before dispatch, so no-penalty smooth rows follow the L2 branch. A simplified view is:

```text
shared PenalizedGLM direct fit with solver="auto"
├── squared_error + L2/none              → CPU exact / GPU Newton
├── quantile + L2/none                   → IRLS
├── quantile + L1/ElasticNet             → ordinary FISTA
├── quantile + SCAD/MCP                  → Proximal IRLS-CD
├── quantile + Group SCAD/MCP            → Group Proximal IRLS-LLA
├── smooth non-Gaussian GLM + L2/none    → Newton
├── squared_error + convex sparse        → FISTA
├── gamma / inverse-Gaussian + sparse    → FISTA
├── logistic / poisson / NB + sparse     → FISTA-BB
├── tweedie + sparse                     → CPU FISTA-BB / GPU FISTA
├── SCAD/MCP (other scalar routes)       → FISTA-LLA
├── adaptive L1                          → initialize adaptive weights, then convex sparse FISTA/FISTA-BB policy
└── other group penalties                → group-aware FISTA / FISTA-LLA
```

For Quantile L2/no-penalty objectives, explicit `solver="irls"` selects the same algorithm as `auto`, while explicit `solver="fista"` executes ordinary FISTA and is never silently substituted by IRLS. Automatic Quantile Group SCAD/MCP uses Group Proximal IRLS-LLA for direct fitting and cross-validation; an explicit Group SCAD/MCP `solver="fista"` remains ordinary group proximal FISTA and is not rewritten into that automatic route. The Group Proximal IRLS-LLA surrogate equations and weighting semantics are given in the [Quantile Regression model page](../models/regression/quantile.md). Quantile FISTA-BB, estimator/CV L-BFGS, and ADMM requests are unsupported and raise an error before numerical iteration. Direct low-level L-BFGS accepts Quantile calls with omitted or uniform weights and rejects non-uniform weights. Sparse Quantile ordinary FISTA and SCAD/MCP Proximal IRLS-CD are separate estimator algorithms.

For the full family/backend/problem-size rules, including Poisson and Negative-Binomial sparse CV, see the [Solver × Penalty Compatibility Matrix](solver-penalty-matrix.md).

`PenalizedGLM_CV` has a related but intentionally separate smooth-L2 policy. With `solver="auto"`, Quantile L2/no-penalty candidates and selected final refits use IRLS; an explicit `solver="fista"` request remains authoritative for both CV child fits and the selected full-data refit. Gamma, Inverse-Gaussian, and Negative-Binomial L2 CV/final-refit routes use L-BFGS, while logistic, Poisson, and Tweedie L2 rows use Newton. Consult the compatibility matrix rather than inferring CV behavior from the direct-fit tree.

`sample_weight` does not change an explicitly requested solver. Unsupported weighted combinations raise instead of selecting a different solver.

<a id="quantile-low-level-solvers"></a>

## Quantile low-level solver calls

This section is for callers of functions exported by `statgpu.solvers` and of `QuantileLoss.irls()`. For estimator selection, use the [Quantile model guide](../models/regression/quantile.md) and the [compatibility matrix](solver-penalty-matrix.md).

<a id="quantile-solver-scope"></a>

### Supported scope and model-interface differences

Quantile/check (pinball) loss is non-smooth. Ordinary FISTA is available on supported sparse convex estimator paths and can also be requested explicitly for Quantile L2/no-penalty objectives; `solver="auto"` continues to prefer IRLS for those L2/no-penalty rows. This Quantile use is an explicitly supported first-order proximal/subgradient method, not a claim that textbook smooth-gradient FISTA convergence theory applies to pinball loss.

FISTA-BB, shared ADMM, Newton, Proximal Newton, and L-BFGS-B do not support Quantile. Direct low-level ordinary L-BFGS accepts Quantile calls with omitted or uniform weights, whereas estimator/CV `solver="lbfgs"` is unsupported and genuine non-uniform Quantile L-BFGS weights raise an error.

### Inputs and supported weights

For Quantile calls to `fista_solver`, `lbfgs_solver`, `QuantileLoss.irls()`, `proximal_irls_quantile_solver`, and `fista_lla_path`, supply real finite `X` with shape `(n, p)` and one-dimensional `y` with shape `(n,)`, with matching row counts and at least one observation. Invalid shapes and non-finite values raise `ValueError` before numerical iteration. A one-column response matrix is not accepted in place of a vector.

Supported analytic weights have shape `(n,)`, contain finite nonnegative values, and have a positive sum. They define the normalized weighted pinball objective, dividing the weighted loss by the sum of weights. Ordinary FISTA, Quantile IRLS, and the Quantile continuation solvers support these weights. Direct `lbfgs_solver` accepts only omitted or uniform weights for Quantile; non-uniform weights raise an error. This low-level compatibility does not make estimator/CV `solver="lbfgs"` available for Quantile.

| Callable | Additional input controls |
|---|---|
| `fista_solver` | Positive integer `max_iter`; finite positive `tol`; boolean `cv_mode`; `lipschitz_L=None` or a finite positive value. Optional `init_coef` is a finite real vector of length `p`. |
| `lbfgs_solver` | Positive integer `max_iter` and `history_size`; finite positive `tol`; optional finite real `init_coef` of length `p`. |
| `QuantileLoss.irls()` | At least one feature; boolean `fit_intercept`; positive integer `max_iter`; finite positive `tol` and `eps`, with `eps` large enough for finite float64 weights. Optional `init_coef` matches the supplied design columns. |
| `proximal_irls_quantile_solver` | Scalar SCAD/MCP; boolean `fit_intercept`; positive integer `max_lla_per_step`; finite positive `tol` and `lla_tol`. `max_iter=None` sets an IRLS iteration limit of 100 for each inner solve; otherwise use a positive integer or a list/tuple with one positive integer per path value. |
| `fista_lla_path` | Scalar or group SCAD/MCP; boolean `fit_intercept` and `return_path`; positive integer `max_lla_per_step`; finite positive `tol` and `lla_tol`; positive integer `max_iter` or one positive integer per path value in a list/tuple. Optional `init_coef` is a finite real vector of length `p`, excluding the intercept; `init_intercept` is a finite real scalar. |

For both continuation functions, `alpha_path` must be a non-empty one-dimensional sequence of finite positive values in non-increasing order from the continuation start to the target. SCAD requires finite `a > 2`; MCP requires finite `gamma > 1`. Boolean values are not accepted as iteration counts, tolerances, path values, or penalty shape parameters. Invalid controls raise `ValueError` rather than being silently coerced.

### Return values and convergence warnings

`proximal_irls_quantile_solver` returns `(coef, intercept, n_iter)`, with NumPy `coef` of shape `(p,)`, a scalar intercept, and the total number of completed IRLS updates across continuation and LLA steps. The intercept is zero when `fit_intercept=False`.

`fista_lla_path` returns the same three-item layout by default. With `return_path=True`, it returns `(coef, intercept, n_iter, path)`. For `m` continuation values, `path` contains NumPy arrays `alpha` `(m,)`, `coef` `(m, p)`, `intercept` `(m,)`, and `n_iter` `(m,)`. The path's iteration counts are cumulative, not per-alpha increments.

The numerical method and iteration-count units can differ between default scalar SCAD/MCP calls and group, warm-start, custom-surrogate, or path-reporting calls: the former count IRLS updates, while FISTA-LLA calls count proximal updates. Do not compare those counts as if they measured the same algorithm, or assume that requesting a path only adds reporting.

For these Quantile continuation solvers, failure to satisfy the target-alpha inner or outer stopping criterion produces a `ConvergenceWarning` and returns the final iterate. FISTA-LLA returns its final accepted iterate. A returned coefficient vector or positive iteration count alone is not evidence of convergence. Review the warning before using the fit; changing a budget or initialization is a new solve, not proof that the previous result converged.

## References

- Beck, A. & Teboulle, M. (2009). A Fast Iterative Shrinkage-Thresholding Algorithm. *SIAM J. Imaging Sciences*, 2(1), 183-202.
- Barzilai, J. & Borwein, J. M. (1988). Two-Point Step Size Gradient Methods. *IMA J. Numer. Anal.*, 8(1), 141-148.
- O'Donoghue, B. & Candes, E. (2015). Adaptive Restart for Accelerated Gradient Schemes. *Foundations of Computational Mathematics*, 15(3), 715-732.
- Lee, J. D., Sun, Y. & Saunders, M. A. (2014). Proximal Newton-Type Methods for Minimizing Composite Functions. *SIAM J. Optimization*, 24(3), 1420-1443.
- Liu, D. C. & Nocedal, J. (1989). On the Limited Memory BFGS Method for Large Scale Optimization. *Mathematical Programming*, 45, 503-528.
- Byrd, R. H., Lu, P., Nocedal, J. & Zhu, C. (1995). A Limited Memory Algorithm for Bound Constrained Optimization. *SIAM J. Scientific Computing*, 16(5), 1190-1208.
- Boyd, S. et al. (2011). Distributed Optimization and Statistical Learning via ADMM. *Foundations and Trends in Machine Learning*, 3(1), 1-122.
- Fan, J. & Li, R. (2001). Variable Selection via Nonconcave Penalized Likelihood. *JASA*, 96, 1348-1360.
- Zou, H. & Li, R. (2008). One-step Sparse Estimates in Nonconcave Penalized Likelihood Models. *Annals of Statistics*, 36(4), 1509-1533.
