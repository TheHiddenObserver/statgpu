# Elastic Net 弹性网络

> 语言：中文  
> 最后更新：2026-12-31<br>
> 页面定位：模型文档  
> 切换：[English](../../../en/models/regression/elastic-net.md)

## 概述

`ElasticNet` 用于连续响应的线性回归，结合 L1 与 L2 正则化，在稀疏特征选择（Lasso）和系数收缩（Ridge）之间取得平衡。

## 什么时候使用 Elastic Net？

如果希望部分系数精确为零，但相关预测变量又使纯 Lasso 的选择不够稳定，可以考虑 Elastic Net。只需要稳定收缩、不需要稀疏性时，Ridge 更简单；对于事先确定、维数不高且不需要收缩惩罚的模型，可使用[线性回归](linear-regression.md)。入选变量不自动代表因果效应。

## 目标函数

Elastic Net 优化问题为：

$$
\min_{b,\beta}\frac{\sum_{i=1}^n w_i(y_i-b-x_i^\top\beta)^2}{2\sum_{i=1}^n w_i}+\alpha\lambda\|\beta\|_1+\frac{\alpha(1-\lambda)}{2}\|\beta\|_2^2
$$

这里 n 为行数、p 为特征数，$x_i$ 是 p 维预测变量，$b$ 是不受惩罚的截距，$\beta$ 是斜率。无权重时 $w_i=1$；权重非负且总和为正。`fit_intercept=False` 时固定 b=0。

其中：
- `alpha` (α) 控制整体正则化强度；
- `l1_ratio` (λ) 混合 L1 与 L2：λ=1 对应 Lasso 目标，λ=0 对应纯 L2 目标；
- `1/(2n)` 表示公开 `alpha` 使用平均损失尺度。

**正则化缩放说明**：`ElasticNet` 与 `Ridge` 使用同一平均损失约定，因此 `l1_ratio=0` 时，相同公开 `alpha` 下目标函数退化为对应的 L2 目标。不过 `ElasticNet` 估计器仍保留自己的求解器和推断默认设置；若明确需要 Ridge 的估计器契约，应直接使用 `Ridge`。

## 完整的 CPU 示例

下面生成相关预测变量，只用训练行估计标准化参数，再在留出行上评估预测。示例中的调参值用于演示接口，实际应用应通过验证数据选择。

<!-- learner-example: elasticnet-prediction -->
```python
import numpy as np
from statgpu.linear_model import ElasticNet
```

<a id="cpu-data"></a>

### 准备相关预测变量

在同一会话中依次运行以下代码块。`X_raw` 的形状为 `(400, 8)`，每行是一条观测，每列是一个预测变量；`y` 是形状为 `(400,)` 的连续响应。前两列相关，前三列产生信号。

```python
rng = np.random.default_rng(7)
X_raw = rng.normal(size=(400, 8))
X_raw[:, 1] = 0.8 * X_raw[:, 0] + 0.2 * rng.normal(size=400)
y = 0.4 + X_raw @ np.array([1.2, 0.8, -0.7, 0, 0, 0, 0, 0])
y += rng.normal(scale=0.5, size=400)
```

### 仅用训练行估计缩放参数

留出最后 100 行。用前 300 行计算均值和标准差，再将同一变换应用于训练集与测试集。模拟数据各列方差均为正；处理自己的数据时，应先处理常量列。

```python
mean = X_raw[:300].mean(axis=0)
scale = X_raw[:300].std(axis=0)
X = (X_raw - mean) / scale
X_train, X_test = X[:300], X[300:]
y_train, y_test = y[:300], y[300:]
```

### 拟合预测模型

先用固定的 `alpha` 与 L1/L2 混合比例演示接口。系数推断在本页后面的独立步骤介绍。

```python
model = ElasticNet(
    alpha=0.08, l1_ratio=0.5, solver="fista", device="cpu",
    max_iter=5000, tol=1e-8, compute_inference=False,
)
model.fit(X_train, y_train)
```

### 预测并查看入选列

每条测试观测得到一个预测响应。应结合留出 R² 查看系数，不能只凭稀疏程度判断效果。

```python
prediction = model.predict(X_test)
print("coef:", np.round(model.coef_, 3))
print("selected columns:", np.flatnonzero(np.abs(model.coef_) > 1e-8))
print("predictions:", np.round(prediction[:3], 3))
print("held-out R2:", round(float(model.score(X_test, y_test)), 3))
```
<!-- example-end: elasticnet-prediction -->

使用这个随机种子，CPU 输出约为：系数 `[0.938, 0.834, -0.552, 0, 0, 0, 0, 0]`，入选列 `[0, 1, 2]`，预测值 `[-1.575, 1.710, 1.476]`，留出 R² 为 `0.936`。本次拟合保留了相关的第 0、1 列，五个噪声列的系数为零。较高的测试 R² 说明在这组模拟留出数据上的预测效果，不代表入选变量已经成为经过检验的科学发现。不同数值环境可能产生小幅浮点差异。

### 结果解释与参数选择

- `coef_` 按输入列顺序保存系数。由于示例标准化了 `X`，特征增加一个单位表示增加一个训练集标准差。`intercept_` 与 `coef_` 都属于预测拟合结果。
- 正 `l1_ratio` 允许系数精确为零。示例打印的入选列序号只是惩罚拟合的数值摘要，不代表具有错误率控制保证的发现。
- `predict(X_new)` 返回一维响应预测，`score(X_new, y_new)` 返回 R²。新数据上的 R² 可能为负，训练 R² 也不能证明泛化能力。
- `alpha` 越大，总体正则化越强；`l1_ratio` 越接近 1 越偏向稀疏，越接近 0 越偏向 L2 收缩。预测任务应通过验证数据或 `ElasticNetCV` 同时选择两者，并单独保留最终测试集。
- 每次划分只在训练部分估计预处理参数。除以标准差前先移除或处理常量列；不要在交叉验证前用全部数据估计中心化与缩放参数。

## 输入与预测要求

`X` 应为有限数值组成的 `(n_samples, n_features)` 矩阵，`y` 为一维响应。预测时必须保持训练时的列顺序与预处理方式。拟合接口为 `fit(X=None, y=None, sample_weight=None, initial_coef=None, **kwargs)`；可选的非负分析权重（analytic weights）进入归一化加权损失。`initial_coef` 通过 `fit` 提供初始系数，构造函数没有 `warm_start` 参数。当前实现仍会保留该初值；后续拟合省略 `initial_coef` 并不会将它清除。若要恢复默认初始化，应新建估计器，尤其是在改变特征数量时；旧初值的长度与新输入不一致会导致维度错误。共享的可选公式接口通过拟合关键字接受 `formula=` 与 `data=`。

加权评价需通过 `score(X, y, sample_weight=weights)` 单独传入权重：每行对应一个
有限非负值，且总和为正。当前平方损失 `score` 路径不能可靠地拒绝负权重，甚至可能
返回大于 1 的无效 R²，因此评分前应自行检查这些条件。训练时的权重验证不覆盖新的
评价权重向量。

## 路径

`statgpu.linear_model.ElasticNet`

## 估计方程

下方 KKT 方程与优化伪代码使用无权重的中心化 X/y。有分析权重时，应使用后文纠偏部分定义的归一化平方根加权工作数组；只中心化不能消去非均匀权重。

消去未惩罚截距（等价地，在中心化数据上）后，系数满足 KKT 条件：

$$
\frac{1}{n} X^\top (X\hat{\beta} - y) + \alpha(1-\lambda)\hat{\beta} + \alpha\lambda \cdot \partial\|\hat{\beta}\|_1 = 0.
$$

## 估计算法

直接拟合支持 CPU、CuPy GPU 与 PyTorch GPU。`solver` 在所有后端上都决定实际使用的算法，`device` 单独控制执行位置。历史 `cpu_solver` 参数已进入弃用流程，不再决定直接拟合使用的 CPU 算法。参见 [惩罚模型求解器 API 迁移指南](../../guides/penalized-solver-api-migration.md)。

默认使用 **FISTA**（快速迭代收缩阈值算法），也就是带 Nesterov 加速的近端梯度法。其他求解器能否使用，以公开的求解器兼容性约束为准。

### 近端更新

令 `z` 为当前系数向量（FISTA 中为外推点），`step > 0` 为步长。在 `z` 处先执行平方误差的梯度步，再用 Elastic Net 近端算子共同处理 L1/L2 惩罚：

```text
# 平均平方误差项的梯度
grad = (X.T @ X @ z - X.T @ y) / n
beta_tilde = z - step * grad

# Elastic Net 近端更新
beta = soft_threshold(beta_tilde, alpha * l1_ratio * step) / (
    1 + alpha * (1 - l1_ratio) * step
)
```

<a id="收敛检查与停止选项限制"></a>

### 收敛检查与停止选项

直接 `ElasticNet` 拟合（所有 `[0, 1]` 内的 `l1_ratio`）在 CPU FISTA、CPU 坐标下降和
GPU FISTA 上均支持 `stopping="coef_delta"`（默认）与 `stopping="kkt"`。使用
`stopping="kkt"` 时，求解器会计算精确的 Elastic Net KKT 残差并与 `tol` 比较，
记录 `converged_`（达标为 `True`，耗尽 `max_iter` 为 `False`），并在耗尽迭代预算时发出
`ConvergenceWarning`。对不支持的求解器（例如 `solver="admm"`），请求 `stopping="kkt"`
会明确抛出 `ValueError`。特征尺度悬殊仍会减慢近端算法收敛：应使用训练数据缩放特征并检查
`converged_`。单独的 Lasso CV/路径辅助算法有自己的停止逻辑，数值最优性与统计有效性仍是不同问题。

## 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `alpha` | `1.0` | 总体正则化强度 |
| `l1_ratio` | `0.5` | L1 惩罚占比：0=纯 L2 目标，1=Lasso 目标 |
| `fit_intercept` | `True` | 拟合不受惩罚的截距 |
| `max_iter` | `1000` | 最大求解迭代次数 |
| `tol` | `1e-4` | 收敛容差 |
| `stopping` | `"coef_delta"` | 直接 `ElasticNet` 停止准则：`"coef_delta"`（默认）或 `"kkt"`（在 FISTA/FISTA-BB/坐标下降上执行精确 KKT 检查并记录 `converged_`；对 `solver="admm"` 等不支持求解器抛出 `ValueError`） |
| `device` | `"auto"` | `"auto"`、`"cpu"`、`"cuda"`（CuPy）或 `"torch"` |
| `n_jobs` | `None` | 适用 CPU 路径的并行度 |
| `solver` | `"fista"` | 与后端无关的直接拟合优化方法 |
| `cpu_solver` | `"fista"` | **弃用兼容参数**；新代码请使用 `solver` |
| `lipschitz_L` | `None` | 可选的用户指定 Lipschitz 常数 |
| `gpu_memory_cleanup` | `False` | 在支持的后端上于拟合后释放内存池 |
| `compute_inference` | `False` | 计算拟合后系数推断 |
| `inference_method` | `"debiased"` | `"debiased"`、`"post_selection_ols"` 或 `"bootstrap"`；`cpu_ols` / `gpu_ols` 暂时作为弃用别名接受 |
| `nodewise_alpha` | `None` | 纠偏推断中逐节点 Lasso 的惩罚强度；可显式指定正数；省略时，根据标准化后的设计矩阵自动确定 |
| `cov_type` | `"nonrobust"` | 协方差约定：`debiased` 与 `bootstrap` 仅支持 `"nonrobust"`（请求 HC/HAC 抛出 `NotImplementedError`）；`post_selection_ols` 支持 `nonrobust`、HC0–HC3 与 HAC |
| `hac_maxlags` | `None` | `post_selection_ols` 的非负 HAC 滞后阶数；与 `debiased` 组合时抛出 `NotImplementedError` |

公开接口不单独提供 `backend`、`warm_start` 或 `random_state` 构造参数。计算后端由 `device` 控制；可通过 `fit(initial_coef=...)` 提供初始系数，但需注意前面说明的重复拟合限制。

## 协方差/推断

去偏推断先拟合通常的惩罚回归，再做额外计算以修正部分收缩偏差。“逐节点
Lasso”指依次把每一列特征当作临时响应，用其余特征预测它。例如有三列特征时，
第一个辅助回归用第 2、3 列预测第 1 列，而不是预测原响应 y。这些辅助回归
估计特征之间的关系，构造后续修正所需的近似逆矩阵（精度矩阵）。
`nodewise_alpha` 控制辅助回归的惩罚，原模型的 `alpha` 则控制预测拟合。
修正后的系数及区间用于推断报告，原来的预测系数保持不变；区间是否有效仍
取决于相应模型与高维推断假设。

`ElasticNet` 默认仅进行估计。设置 `compute_inference=True` 后，通过共享的惩罚线性模型推断框架执行拟合后推断。默认 `inference_method="debiased"` 与稀疏高斯 Lasso 路径使用同一套标准化逐节点 Lasso 一步纠偏构造，用于构造近似精度矩阵，并计算纠偏系数、标准误、z 统计量、p 值和置信区间。其统计有效性仍依赖设计、稀疏性、正则化尺度和模型假设；纠偏 Lasso 文献提供主要理论背景，但不等于对任意 `l1_ratio` 都自动给出无条件保证。推断成功后可调用 `summary()`。

| 参数 | 默认值 | 含义 |
|------|--------|------|
| `compute_inference` | `False` | 启用拟合后系数推断 |
| `inference_method` | `"debiased"` | `"debiased"`、`"post_selection_ols"` 或 `"bootstrap"` |
| `nodewise_alpha` | `None` | `debiased` 的逐节点精度矩阵调参；可显式指定正数；省略时，根据标准化后的设计矩阵自动确定 |
| `cov_type` | `"nonrobust"` | 协方差约定：`debiased` 与 `bootstrap` 仅支持 `"nonrobust"`（请求 HC/HAC 抛出 `NotImplementedError`）；`post_selection_ols` 支持 `nonrobust`、HC0–HC3 与 HAC |
| `hac_maxlags` | `None` | `post_selection_ols` 的非负 HAC 滞后阶数；与 `debiased` 组合时抛出 `NotImplementedError` |

`nodewise_alpha` 与主模型 `alpha` 完全不同：它只影响纠偏推断中的近似精度矩阵，不改变惩罚预测拟合。省略时，statgpu 对已经完成中心化/加权处理的工作设计矩阵进行标准化，并采用

$$
\lambda_{\mathrm{nw}}
=\sqrt{\frac{2\log(\max(p,2))}{n_{\mathrm{nw}}}}.
$$

无分析权重时 $n_{\mathrm{nw}}=n$；非均匀分析权重下使用 Kish 型有效样本量。该规则不依赖响应变量尺度，因此只改变 `y` 的计量单位不会改变基于设计矩阵的精度矩阵估计。成功的多特征纠偏推断通过 `nodewise_alpha_` 暴露解析出的实际值，并在 `_inference_result.metadata` 中记录调参来源、有效样本量和 KKT 残差。单特征问题直接使用解析精度矩阵，不需要逐节点惩罚参数。

`post_selection_ols` 是与硬件无关的规范活跃集诊断。统一封装类中历史 `cpu_ols` 与 `gpu_ols` 同时进入弃用期，一个兼容周期内仍接受并发出 `FutureWarning`，随后映射到 `post_selection_ols`；它们不负责选择设备。

`post_selection_ols` 先根据惩罚模型拟合得到的系数确定活跃集，再在本次拟合实际使用的后端上，只对该活跃集执行无惩罚 OLS；传入 `sample_weight` 时则执行 WLS。原始 `coef_` 不变，仍用于预测；活跃集重拟合结果通过 `_params`、`_inference_result` 等字段用于推断和报告。

选择后 OLS 仍属于启发式诊断，不提供一般意义上的选择性推断覆盖保证。其推断以已经选定的正则化参数为条件，也不会改变原始惩罚拟合系数。

设备选择与统计方法正交：显式 `cpu` / `cuda` / `torch` 始终以用户请求为准；只有真正的 `device="auto"` 才允许后端原生的 CuPy 或 Torch-CUDA 输入参与自动路由。`post_selection_ols` 复用拟合解析出的后端；CuPy/Torch 的 `debiased` 推断也会把数值推断留在实际执行的 GPU 后端，包括正态参考分布的标量临界值。残差 `bootstrap` 同样使用拟合时记录的 NumPy/CuPy/Torch 后端和具体设备构造重采样响应、执行子模型的数值重拟合，并保留原拟合的惩罚与调参配置。最终报告数组为 NumPy 数组。该路径要求 `sample_weight=None` 且 `cov_type="nonrobust"`，加权或 HC/HAC bootstrap 请求会明确报错。它描述给定调参值时惩罚系数的分布，不修正选择带来的不确定性。

对于带截距的 `debiased` 推断，公开 `coef_`/`intercept_` 继续属于 **惩罚预测拟合**。推断/报告使用纠偏（debiased）斜率 `_params[1:]`，以及与它们配套的原始坐标系截距 `_params[0] = ybar_w - xbar_w @ _params[1:]`；因此第一行标准误/z 值/p 值/置信区间（SE/z/p-value/CI）描述的是该纠偏报告截距，而不是预测 `intercept_`。结果元数据会记录 `intercept_estimator="centered_debiased"` 与 `intercept_influence="centered_nodewise"`。分析权重在 NumPy/CuPy/Torch 上使用同一个加权中心化平均损失问题，因此整体乘以正常数不会改变这套推断。

对于 `ElasticNetCV`，`compute_inference=True` 仅作用于 alpha 与 `l1_ratio` 选定后的最终全数据重拟合；各折模型仍仅用于估计和评分。`nodewise_alpha` 也只属于最终重拟合的推断配置，不进入候选网格或折内评分；推断成功时，外层 `nodewise_alpha_` 与最终 `estimator_` 一致。当前 `ElasticNetCV` 仍固定最终推断方法为 `debiased`，这是当前推断方法选择的限制。

### 纠偏报告公式

记 $\widetilde X,\widetilde y$ 为中心化工作设计/响应；有分析权重时，第 i 行再乘以 $\sqrt{n w_i/\sum_j w_j}$。不拟合截距时不中心化。$M$ 为逐节点回归估计的近似 Gram 逆矩阵，$\widehat\Sigma=\widetilde X^\top\widetilde X/n$。报告斜率及模型式协方差为

$$
\hat\theta_{\mathrm{db}}=\hat\beta+
\frac{M\widetilde X^\top(\widetilde y-\widetilde X\hat\beta)}{n},
\qquad
\widehat V_{\mathrm{db}}=\frac{\hat\sigma^2}{n}M\widehat\Sigma M^\top.
$$

实现以工作残差平方和除以 $\max(n-s,1)$ 估计 $\hat\sigma^2$，s 为非零惩罚斜率数。标准误为协方差对角元平方根，z 统计量与正态参考 95% 区间使用纠偏斜率。这是模型式（`cov_type="nonrobust"`）构造：对 `debiased` 推断请求 `cov_type="hc0"` 至 `"hc3"`、`"hac"` 或非 `None` 的 `hac_maxlags` 会明确抛出 `NotImplementedError`。[方法与协方差表](../../reference/linear-model-api.md#covariance-and-inference-behavior)区分了 `debiased`、`post_selection_ols`、`bootstrap` 的行为。

### 尝试显式逐节点调参

先按顺序运行前面的完整 [CPU 示例](#完整的-cpu-示例)，再继续本节；复用 `X_train`、`y_train`，保持原来的预测配置。`nodewise_alpha` 只调整精度矩阵计算，不负责选择预测惩罚，也不使用测试响应。0.08 仅为示意值。

<!-- example-requires: elasticnet-prediction -->
<!-- learner-example: elasticnet-nodewise -->
```python
model_db = ElasticNet(
    alpha=0.08, l1_ratio=0.5, solver="fista", device="cpu",
    max_iter=5000, tol=1e-8, compute_inference=True,
    inference_method="debiased", nodewise_alpha=0.08,
)
model_db.fit(X_train, y_train)
```

推断成功后，查看实际采用的逐节点惩罚和区间维度。参数共有九行：截距与八个斜率。这些区间描述去偏报告估计，不是保持不变的惩罚预测系数。

```python
print("Node-wise alpha:", model_db.nodewise_alpha_)
print("Interval shape:", model_db._conf_int.shape)
```
<!-- example-end: elasticnet-nodewise -->

<a id="weighted-training-diagnostics"></a>

### 加权训练诊断

完成加权 `debiased` 推断后，当前 `rsquared` 使用变换后的工作响应，并再次进行
中心化，因此可能与原始观测上的加权 R² 相差很大；`rsquared_adj` 也受此影响。
基于残差的 `fvalue`/`f_pvalue` 诊断同样使用这一错误的总离差。
请按前面的要求验证评价权重，再用原始响应与预测调用
`score(X, y, sample_weight=weights)`。该限制不改变拟合得到的预测系数。
关闭推断时，训练诊断属性则可能为 `None`。

<!-- learner-example: elasticnet-weighted-score -->
```python
import numpy as np
from statgpu import ElasticNet
```

这个独立的极端权重示例有 20 条观测、两个预测变量，最后一行权重很大。它有意使用与预测教程不同的数据，以便看清诊断差异。

```python
rng = np.random.default_rng(25)
X = rng.normal(size=(20, 2))
y = np.arange(20.0) + 2 * X[:, 0]
weights = np.r_[np.ones(19), 1000.0]
```

开启去偏推断以重现前述情形，然后用原始观测和同一组有效权重评分。

```python
model = ElasticNet(
    alpha=0.3, device="cpu", max_iter=5000, tol=1e-8, compute_inference=True,
)
model.fit(X, y, sample_weight=weights)
```

读取显式计算的评分，而非受影响的训练属性：

```python
weighted_r2 = model.score(X, y, sample_weight=weights)
print("Weighted training R2:", round(weighted_r2, 3))
```
<!-- example-end: elasticnet-weighted-score -->

输出为 `Weighted training R2: 0.180`，描述训练拟合程度，不是留出表现。
开启纠偏推断不会改变这个评分，但当前 `rsquared` 属性在同一数据上会报告约 −2.262。

## 可选 GPU 使用

要在 GPU 上重复前面的[预测拟合](#cpu-data)，保持准备好的数据及 `solver="fista"`，仅将 `device` 改为 `"cuda"`（CuPy CUDA）或 `"torch"`（Torch CUDA）。相应后端必须已安装且可用，显式请求不会静默切换到 CPU。详见[设备与内存](../../guides/device-and-memory.md)。性能取决于数据维度、类型、硬件、数据位置与传输成本，应对实际工作负载进行测试。

## 输出属性

拟合后可用以下属性：

| 属性 | 说明 |
|------|------|
| `coef_` | 用于预测的惩罚拟合系数 |
| `intercept_` | 用于预测的惩罚拟合截距 |
| `n_iter_` | 实际执行的迭代次数；达到预算上限不代表已收敛 |
| `converged_` | 直接 FISTA/FISTA-BB/坐标下降拟合公布的布尔收敛标记（满足所选 `stopping` 准则为 `True`，耗尽 `max_iter` 为 `False`）；不公布该标记的求解器无此属性 |
| `nodewise_alpha_` | 多特征 `debiased` 推断成功后解析出的逐节点调参值；其他情况为 `None` |
| `_params` | 推断成功时用于报告的参数向量；`debiased` 下包含相互一致的纠偏截距与纠偏斜率；`post_selection_ols` 下保存按完整参数布局嵌入的活跃集 OLS/WLS 重拟合结果 |
| `_inference_result` | 结构化推断结果，以及数值后端和逐节点调参的元数据 |
| `aic` | 可用时的兼容性代入式拟合诊断；不是考虑惩罚项有效自由度后的信息准则 |
| `bic` | 可用时的兼容性代入式拟合诊断；不是考虑惩罚项有效自由度后的信息准则 |

方法：`fit(X, y)`, `predict(X)`, `score(X, y)`, `summary()`

## 常见误区与完整 API

- `summary()` 要求推断成功；默认 `compute_inference=False` 时，应查看系数、预测与评分结果。
- 选择后 OLS 是在入选变量上的诊断，并不普遍修正先搜索变量带来的不确定性。纠偏报告系数可能不同于预测系数，详见前面的推断说明。
- 达到 `max_iter` 可能表示数值精度尚不足。先检查警告、迭代次数和特征尺度，再比较更严格容差或更大迭代次数下的结果。
- 显式 `device="cuda"` 或 `device="torch"` 要求对应的 GPU 后端可用，不会静默转到 CPU。详见[设备与内存](../../guides/device-and-memory.md)。
- 改用其他求解器前先核对[求解器与惩罚兼容矩阵](../../guides/solver-penalty-matrix.md)，`device` 不能替代 `solver`。

[完整 ElasticNet API 参考](../../reference/linear-model-api.md#elasticnet)包含 `predict(X, return_cpu=True)`、加权 `score(X, y, sample_weight=None)`、公式输入、报告字段与推断限制。继承方法见[共享参考](../../reference/estimator-api.md)。另请查阅 [ElasticNetCV 构造参数](../../reference/linear-model-api.md#elasticnetcv)与含可运行示例的 [CV 流程/结果](../../reference/linear-model-api.md#cv-methods-and-results)，直接拟合和 CV 参数不同。

### 调整接近 Ridge 的混合比例

使用 `ElasticNetCV(l1_ratio=0)` 或很小的正混合比例时，请显式提供正数 `alphas`
网格，覆盖希望比较的收缩强度。当前自动网格把中心化设计与响应的加权平均交叉乘积除以
`max(l1_ratio, 1e-6)`；比例为零时，候选惩罚可能全部过大，从而错过有用的 Ridge
拟合。这是网格生成的限制；直接调用 `ElasticNet(l1_ratio=0, alpha=...)` 仍然拟合
Ridge 目标。自动规则即使在 `fit_intercept=False` 时也会中心化 X/y；这种情况同样
宜显式提供网格，并检查候选范围及验证损失。

## 数值验证

比较 Elastic Net 拟合时，应对齐平均损失目标、`alpha`、`l1_ratio`、特征尺度、
截距处理、权重和收敛精度。`l1_ratio=0` 时，若参考实现使用求和损失目标，应按
Ridge 的约定换算 alpha。预测系数与拟合后推断估计应分别比较，并对齐推断方法
及协方差假设。

贡献者可查阅[验证参考](../../../../dev/references/model-validation.md#lasso-and-elastic-net)。

## 参考文献

- Zou, H., & Hastie, T. (2005). Regularization and variable selection via the Elastic Net. *Journal of the Royal Statistical Society: Series B*, 67(2), 301-320.
- Beck, A., & Teboulle, M. (2009). A fast iterative shrinkage-thresholding algorithm for linear inverse problems. *SIAM Journal on Imaging Sciences*, 2(1), 183-202.
- van de Geer, S., Buhlmann, P., Ritov, Y., & Dezeure, R. (2014). On asymptotically optimal confidence regions and tests for high-dimensional models. *Annals of Statistics*, 42(3), 1166-1202.
