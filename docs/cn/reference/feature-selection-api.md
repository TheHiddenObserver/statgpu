# 特征选择 API 参考

> 语言：中文  
> 最后更新：2026-12-31  
> 切换：[English](../../en/reference/feature-selection-api.md)

本页覆盖 `statgpu.feature_selection` 的八个导出：`StepwiseSelector`、`stepwise_selection`、`KnockoffResult`、`knockoff_filter`、`fixed_x_knockoff_filter`、`model_x_knockoff_filter`、`KnockoffSelector`、`FixedXKnockoffSelector`。除 `KnockoffResult` 外均有顶层 `statgpu` 别名。这些选择器不继承 BaseEstimator 的 p 值/bootstrap 辅助方法。

Knockoff 的原理与方法选择见[总览](../models/feature-selection/knockoff.md)，完整流程分别见 [Fixed-X 教程](../models/feature-selection/knockoff-fixed-x.md)和 [Model-X 教程](../models/feature-selection/knockoff-model-x.md)。本页统一给出完整接口及设备、随机数、缓存和回退规则。

## StepwiseSelector

```python
StepwiseSelector(model_class, criterion='aic', direction='both', max_features=None, n_jobs=None, verbose=False, **model_kwargs)
stepwise_selection(X, y, model_class=LinearRegression, criterion='aic', direction='both', **model_kwargs)
```

`model_class` 应为可调用对象/类；候选拟合需要兼容的 `fit`、AIC/BIC 诊断，以及你后续需要调用的方法。构造参数、全部七个公开方法、选择结果/历史字段、贪心搜索行为、替代评分与限制，完整列于[逐步选择入门页](../models/feature-selection/README.md#如何选择参数)。

`stepwise_selection` 返回已拟合选择器。关键字可包含 `max_features`、`n_jobs`、`verbose` 等选择器控制以及模型配置；选择器参数由 StepwiseSelector 处理，不会继续转交模型。`fit`/`score` 接受一维响应或会被展平的单列响应。StepwiseSelector 不提供 `fit_transform`、`get_support`、样本权重、公式输入或系数推断接口；转换使用 `fit(...).transform(...)`，索引读取 `selected_features_`。

`get_params(deep=True)` 仍返回扁平字典。`set_params` 把选择器控制项以外的名称
当作包装模型的构造关键字，未知模型参数可能直到 `fit` 才报错。返回选择器不代表
评分全部有效：初始无穷大评分可能阻止接受有限的改进结果；后向搜索失败时，特征数
可能超过 `max_features`。使用所选模型前，应检查准则历史全部有限且满足数量上限，
详见[非有限评分限制](../models/feature-selection/README.md#nonfinite-score-limitations)。

## Knockoff 函数与构造函数

```python
fixed_x_knockoff_filter(X, y, q=0.1, method='corr_diff', fdr_control='knockoff_plus', random_state=None, backend='auto', Xk=None, compat_mode='statgpu', lasso_cv_impl='auto', lasso_fast_profile='off')

model_x_knockoff_filter(X, y, q=0.1, method='corr_diff', fdr_control='knockoff_plus', random_state=None, backend='auto', Xk=None, compat_mode='statgpu', lasso_cv_impl='auto', lasso_fast_profile='off', modelx_covariance_shrinkage=0.2, modelx_s_scale=0.999, modelx_draws=None, modelx_shrinkage='ledoitwolf', modelx_smatrix_method='mvr', knockpy_sampler=None, knockpy_sampler_method=None)

knockoff_filter(X, y, knockoff_type='fixed_x', q=0.1, method='corr_diff', fdr_control='knockoff_plus', random_state=None, backend='auto', Xk=None, compat_mode='statgpu', lasso_cv_impl='auto', lasso_fast_profile='off', modelx_covariance_shrinkage=0.2, modelx_s_scale=0.999, modelx_draws=None, modelx_shrinkage='ledoitwolf', modelx_smatrix_method='mvr', knockpy_sampler=None, knockpy_sampler_method=None)

KnockoffSelector(knockoff_type='fixed_x', q=0.1, method='corr_diff', fdr_control='knockoff_plus', random_state=None, backend='auto', compat_mode='statgpu', lasso_cv_impl='auto', lasso_fast_profile='off', modelx_covariance_shrinkage=0.2, modelx_s_scale=0.999, modelx_draws=None, modelx_shrinkage='ledoitwolf', modelx_smatrix_method='mvr', knockpy_sampler=None, knockpy_sampler_method=None)

FixedXKnockoffSelector(q=0.1, method='corr_diff', fdr_control='knockoff_plus', random_state=None, backend='auto', compat_mode='statgpu', lasso_cv_impl='auto', lasso_fast_profile='off')
```

fixed-X 函数/类只接受其签名中的共享参数子集。`modelx_*` 与采样器参数用于 model-X 分支，不会改变 fixed-X 结果。函数返回 `KnockoffResult`，选择器构造函数返回未拟合对象。

| 参数 | 默认值 | 含义与限制 |
|---|---|---|
| `X, y` | `required` | 有限数值 X `(n,p)` 与 y `(n,)`，行数一致。 |
| `knockoff_type` | `"fixed_x"` | 仅统一函数/选择器：`fixed_x` 或 `model_x`。 |
| `q` | `0.1` | 严格位于 `(0, 1)` 内的有限实数目标错误率；`NaN`、无穷大、布尔值或越界取值均会抛出 `ValueError`。不是系数置信水平。 |
| `method` | `"corr_diff"` | `corr_diff`、`ols_coef_diff`、`lasso_coef_diff`，比较原变量与 knockoff 变量重要性。 |
| `fdr_control` | `"knockoff_plus"` | `knockoff_plus` 偏移为 1，`knockoff` 为 0；后者在相应理论下针对不同的修正 FDR 保证。 |
| `random_state` | `None` | 构造或随机统计量拟合的整数种子。原生 Torch model-X 的可重复性范围与 `None` 的行为见下文。 |
| `backend` | `"auto"` | `numpy`、`cupy`、`torch` 或按数组推断的 auto。`torch` 选择计算库；原生 fixed-X 与 model-X 构造遵循 X 的设备，详见 [Torch 设备放置](#torch-device-placement)。这不同于估计器要求 CUDA 的 `device="torch"`。 |
| `Xk` | `None` | 可选外部 `(n,p)` knockoff 矩阵；传给函数或 selector.fit，不传给选择器构造函数。有效性由调用者负责，形状正确不代表可交换性成立。 |
| `compat_mode` | `"statgpu"` | `statgpu` 或 `knockpy`；兼容设置影响构造/统计量约定，可能需要可选包或 CPU 计算。 |
| `lasso_cv_impl` | `"auto"` | `statgpu` 或 `sklearn`；auto 在 knockpy 兼容时选 sklearn，否则选 statgpu。用于 Lasso 统计量。 |
| `lasso_fast_profile` | `"off"` | `off`、`auto`、`moderate`、`aggressive`；可能改变 CV 折数、候选惩罚、迭代预算与容差，进而改变 W 和入选特征，并非保证结果不变的加速开关。对照分析建议从 off 开始。 |
| `modelx_covariance_shrinkage` | `0.20` | 原生 model-X 协方差收缩比例，应在 `[0,1]` 内。 |
| `modelx_s_scale` | `0.999` | 原生 model-X 的 S 矩阵缩放，通常在 `(0,1]` 内。 |
| `modelx_draws` | `None` | 严格正整数或 None；OLS/Lasso 差默认 5 次，相关差默认 3 次。提供 Xk 时使用该矩阵，不重新抽取多个矩阵。 |
| `modelx_shrinkage` | `"ledoitwolf"` | 兼容协方差策略：`ledoitwolf`、`none`/`mle`、`graphicallasso`/`glasso`；实际选择及回退行为见下文。 |
| `modelx_smatrix_method` | `"mvr"` | 请求的兼容 S 矩阵方法；有 knockpy 时传给它，但可能回退为等相关构造，详见下文。 |
| `knockpy_sampler` | `None` | 可选 gaussian/fx/metro/artk 等分发名；仅用于 `compat_mode="knockpy"` 且未提供 `Xk` 的 model-X 构造，其他路径忽略它。当前这些采样器未实现，会抛出 `NotImplementedError`；内置构造请保持 None。 |
| `knockpy_sampler_method` | `None` | 高斯分发子方法，如 mvr/sdp/maxent/equi/ci；不能使未实现的采样器可用。 |

### 选择前验证 q

`fixed_x_knockoff_filter`、`model_x_knockoff_filter`、`knockoff_filter` 与两个选择器
均在 knockoff 构造和统计量计算前强制校验 `np.isfinite(q) and 0 < q < 1`。两种阈值规则下，
`q=np.nan`、无穷大、布尔值或 `(0, 1)` 之外的取值都会直接抛出 `ValueError`，不再返回空选择。
后面的独立示例仍保留调用前检查；统计假设仍需另外满足。

### 兼容模式的实际方法与回退

使用 `compat_mode="knockpy"` 的内置 model-X 构造时，协方差估计在本地 CPU 上执行。`none`/`mle` 使用样本协方差，但最小特征值低于内部阈值时会改用 Ledoit–Wolf。Ledoit–Wolf 和图形 Lasso 使用 sklearn；导入失败时改用样本协方差，`metadata["modelx_covariance_estimator"]` 会报告 `"mle_fallback_no_sklearn"`。

S 矩阵构造会尝试调用 knockpy 中请求的方法。包缺失或**该调用抛出任何异常**时，都会回退为等相关构造；因此，方法名无效也可能返回结果而不是报错。`metadata["modelx_smatrix_method"]` 仅记录请求名称。要判断实际执行的协方差/S 矩阵方法，或与 knockpy 作对照，应检查 `modelx_covariance_estimator` 和 `modelx_smatrix_source`（`"knockpy"` 或 `"equicorrelated_fallback"`）。这些回退标记本身不证明 knockoff 有效，也不保证 FDR 控制。

### Lasso 实现的实际选择

当 sklearn 导入失败，或统计量本身使用 Torch 计算时，`lasso_cv_impl="sklearn"`
可能无提示地改用 statgpu。返回的 `metadata["lasso_cv_impl"]` 记录请求值或 auto
初次解析后的值，不一定是实际执行的实现。显式指定 `lasso_cv_impl="statgpu"`
可避免这种歧义。在 knockpy 兼容模式之外，两种实现的截距与交叉验证设置也不同，
不能仅凭统计量名称相同就认为结果数值等价。

<a id="torch-device-placement"></a>

### Torch 设备放置

`backend="torch"` 选择 Torch 计算库，本身不请求 CUDA。原生 fixed-X 构造与
model-X 自动构造（`compat_mode="statgpu"`、`Xk=None`）都遵循 X.device。
Torch CPU 输入在
CUDA 可用时仍留在 CPU；CUDA 输入保留其 GPU 编号，不会改用另一默认设备。
原生统计量计算应让 X/y/Xk 位于同一设备。该行为适用于
`model_x_knockoff_filter`、`knockoff_filter(knockoff_type="model_x")` 及
`KnockoffSelector(knockoff_type="model_x")`，也包括自动推断出的 Torch 后端。

需要原生 Torch CPU 构造时，请传入 Torch CPU 张量并设 `backend="torch"`；
NumPy CPU 构造则使用 NumPy X/y 与 `backend="numpy"`。提供经过外部验证的
model-X Xk 可跳过随机构造。必须验证特征对的交换性以及给定 X 后与 y 的
条件独立性，不能只检查形状或设备兼容。使用 `compat_mode="statgpu"`；
Lasso 统计量还应显式设 `lasso_cv_impl="statgpu"`，避免请求兼容模式的 CPU
路径。统计、阈值与 Lasso 缓存限制仍然适用；fixed-X 另有匹配设计假设。

<a id="torch-lasso-device-routing"></a>

### Torch Lasso 的设备选择

上面的输入设备行为描述的是 knockoff 构造。Torch 的 `method="lasso_coef_diff"`
使用原生 Lasso 调参与拟合时会请求 CUDA，不保留输入设备。因此 Torch CPU
输入在 CUDA 不可用时可能失败；传入非默认 GPU 的张量，也不能保证 Lasso
拟合使用该 GPU。这一限制同样适用于提供 Xk 的调用及 fixed-X。
显式指定 `lasso_cv_impl="statgpu"` 不会消除该限制；原生 Torch 统计量即使
请求 `"sklearn"` 也会切换为 statgpu。

若所选统计量适合分析问题，原生 Torch CPU 计算可使用 `corr_diff` 或
`ols_coef_diff`。CPU Lasso 则应使用 NumPy X/y 及外部 Xk（如有），并设置
`backend="numpy"`。这一统计量的设备限制与下文的 Lasso 缓存限制不同，
也不改变构造阶段的设备与种子行为。

### Torch model-X 构造的种子与可重复性

当 `compat_mode="statgpu"` 且 `Xk=None` 时，整数 `random_state` 使构造
抽样可重复，同时不推进全局 Torch 随机数状态。
在输入、设置以及后端、dtype、设备和软件环境相同的条件下，重复构造可得到
相同结果。这不保证跨后端或跨 GPU 的数值相同，也不保证实际 FDR 控制。
`knockoff_filter` 和 `KnockoffSelector` 具有相同的构造行为。

原生 Torch/CuPy 构造在 `random_state=None` 时每次抽样使用种子 0，因而
多次抽样使用相同的构造噪声；若要可重复且分别设定种子的多次抽样，应指定
整数种子。NumPy 构造在 `None` 时
仍不固定种子。有效外部 `Xk` 可跳过构造，但统计量的可重复性仍需单独检查，
尤其是下文的 Lasso 缓存限制。
详见[可重复性说明](../models/feature-selection/knockoff-model-x.md#reproducibility-of-generated-torch-model-x)。

<a id="repeated-lasso-statistic-calls"></a>

### 重复计算 Lasso 统计量

指定整数种子的 `method="lasso_coef_diff"` 调用，在原地修改 X、y 或 Xk 后可能
返回旧统计量：统计量缓存及原生 Lasso 调参依据输入的内存标识复用结果，而不是
当前数值。复用会跨越函数调用和选择器实例。数组内存被回收后再次使用也有相同
风险；仅新建选择器或删除旧数组都不能可靠解决。

需要对变化后的数据进行确定性分析时，应每次使用新的 Python 进程。对于**外部
提供且均为 float64 NumPy 数组的 X/y/Xk**，也可为三个输入都创建新副本，
同时保留全部旧输入且不修改它们。
下面的小例子显式保存这些副本；中心化且相互正交的 X/Xk 满足 fixed-X 的 Gram
矩阵约束，包括中心化投影后的约束。这个特殊正交设计要求 n≥2p+1，
不是任意 X 的通用修复；响应、统计量和阈值假设仍须满足。
大规模分析时，保留旧数组可能消耗较多内存。内部生成 knockoff 时，
调用者不保留临时构造数组，因此应优先采用独立进程。

这个缓存示例检查最大的 W 对应哪一列，不用于说明发现保证：无噪声响应用于
展示输入变化，而且 p=4、默认 q=0.1 时 knockoff+ 不可能有发现。
具有高斯响应的完整选择流程见[中心化配对入门示例](../models/feature-selection/knockoff-fixed-x.md#centered-pair-example)。

请在新的 Python 进程中开始执行下面的代码块。在旧 notebook 会话中重新运行
代码，并不会自动保留之前每次运行的输入引用；若旧数组已释放，应先重启进程。

<!-- api-example: knockoff-fresh-inputs -->
```python
import numpy as np
from statgpu import fixed_x_knockoff_filter

rng = np.random.default_rng(23)
# Orthogonal, centered pairs satisfy the fixed-X Gram constraints here.
n, p = 80, 4
basis, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2*p))]))
X, Xk = basis[:, 1:p+1], basis[:, p+1:2*p+1]
responses = [5 * X[:, 0], 5 * X[:, 1]]
inputs_kept_alive = []
results = []
for response in responses:
    snapshot = tuple(np.array(a, dtype=np.float64, copy=True) for a in (X, response, Xk))
    inputs_kept_alive.append(snapshot)
    x_fit, y_fit, xk_fit = snapshot
    results.append(fixed_x_knockoff_filter(
        x_fit, y_fit, Xk=xk_fit, method="lasso_coef_diff",
        random_state=17, backend="numpy", lasso_cv_impl="statgpu",
    ))
assert np.argmax(results[0].W) == 0
assert np.argmax(results[1].W) == 1
```

`random_state=None` 会禁用这种按种子复用的行为，但不再保证固定种子的可重复性。
`corr_diff` 和 `ols_coef_diff` 不使用这些 Lasso 缓存。更换统计量会改变方法，
因此应事先选择，而不是看到选择结果后再挑选更合意的统计量。

## 选择器方法

`KnockoffSelector` 与 `FixedXKnockoffSelector` 均提供：

| 方法 | 输入/返回值 |
|---|---|
| `fit(X,y,Xk=None)` | 执行选择并返回 **self**，不是结果对象；设置 `result_` 与从零开始的 NumPy `selected_features_`。 |
| `get_support()` | `(p,)` 布尔 NumPy 掩码；没有 `indices` 参数。 |
| `transform(X)` | 要求原始 `(m,p)` 特征布局，返回 `(m,s)` 所选列并保留 NumPy/CuPy/Torch 输入后端和 dtype；列宽不符报错，s 可以为零。 |
| `fit_transform(X,y,Xk=None)` | 在 X/y 上拟合后返回转换的 X，不是预测或留出评价。 |
| `get_params(deep=True)` | 构造配置字典；这些包装类没有嵌套估计器展开。 |
| `set_params(**params)` | 返回 self；有效非空更新清空拟合选择状态，未知参数报错。 |

当前失败的 `fit` 会保留先前成功的选择结果。重新拟合报错后，不要把 `result_`、`get_support()` 或 `transform()` 视为新数据的结果；请新建选择器并完成一次成功拟合。

这些选择器不拟合响应预测模型，没有 `predict`、`score` 或 `summary`。若要评价预测，应在选中训练列上拟合另一个估计器，再对留出数据使用相同列选择；每个训练折内必须重新选择。

## KnockoffResult

`KnockoffResult` 是报告 dataclass，不是拟合估计器。构造时需要 `knockoff_type`、`selected_features`、`W`、`threshold`、`q`、`estimated_fdr`、`q_trajectory`、`method`、`fdr_control`、`random_state`、`backend`；`metadata` 默认新建空字典。通常从过滤函数或 `selector.result_` 获取，无需自行构造。

| 字段 | 含义 |
|---|---|
| `selected_features` | 从零开始的 NumPy `int64` 索引 `(s,)`，允许空选择。 |
| `W` | `(p,)` NumPy `float64` 特征统计量，即使数值计算使用 GPU；较大正数更支持原始特征。 |
| `threshold` | 选择阈值；无合格阈值时可能为无穷大。 |
| `q`、`estimated_fdr` | 请求目标和阈值规则估计量，不是无法直接得知的实际误发现比例。 |
| `q_trajectory` | 按稳定排序后的每个秩记录字典，键为 `rank`、`threshold`、`fdr_hat`、`n_selected`。`fdr_hat` 上限截为 1，`n_selected` 为正统计量前缀计数且下限为 1；绝对统计量并列时，这些秩诊断不能证明最终整个选择集满足阈值规则。 |
| `knockoff_type`、`method`、`fdr_control`、`random_state`、`backend` | 方法与配置标签。 |
| `metadata` | 数据维数、knockoff 来源、抽样次数等构造/统计量细节；兼容路径应检查实际执行信息。 |
| `to_dict()` | 返回全部字段的字典，把 W/索引转为列表，不重新拟合。 |

## 统计与后端边界

理论 knockoff+ 阈值必须在每个不同的绝对统计量阈值处统计**全部**特征。当前并列 |W| 处理可能使用部分前缀计数，低估阈值处的估计 FDR，随后却选入整个并列组。W=[8,8,-8]、q=0.5 时，可能选择 [0,1] 并报告 estimated_fdr=0.5，而理论完整计数比为 1。此类并列阈值输出不能据此声称名义 FDR 控制，详见[入门页警告](../models/feature-selection/knockoff.md#统计量并列时的限制)。



自动 fixed-X 构造通常要求 n≥2p 且列满秩，但只保证 X 中心化，不保证 Xk 中心化。
统计量中心化响应后，两者投影 Gram 可能不同，破坏通常的零假设得分对可交换性。
即使无阈值并列且 n>2p 也有此问题，单纯增加 n 不能修复。
不能因原始 Gram 有效或没有并列就声称名义 FDR 控制，详见
[中心化限制](../models/feature-selection/knockoff-fixed-x.md#generated-fixed-x-centering-limitation)。

外部 Xk 绕过构造，必须检查截距/干扰变量投影后的完整配对约束，不能只检查形状和秩。
[中心化配对入门示例](../models/feature-selection/knockoff-fixed-x.md#centered-pair-example)以 n≥2p+1 构造特殊正交设计，可避开这一几何问题，
但不是任意 X 的通用修复。其他统计、阈值和缓存限制仍然适用。

fixed-X 有限样本解释要求高斯线性响应及独立同方差正态误差；Model-X 则要求
特征配对可交换性、给定 X 后与 y 条件独立，同时允许任意响应关系。
这里估计高斯矩并平均多次抽样统计量，不保证任意特征分布下的 FDR 控制。
假设区别与文献见[响应模型假设](../models/feature-selection/knockoff.md#响应模型假设)。

Knockoff 构造与统计量计算把输入转换为 float64；选择器 `transform` 仅选列，保留输入的原始 dtype。存在原生 NumPy/CuPy/Torch 数值路径，但 `lasso_cv_impl="sklearn"` 或部分 `compat_mode="knockpy"` 构造涉及主机转换、CPU 或可选库。`backend` 不能保证兼容步骤全部留在 GPU。提供 Xk 并显式 `lasso_cv_impl="statgpu"` 的原生路径可避开通用 knockpy CPU 构造。不支持的采样分发会报错，不会自动实现另一个采样器。

<a id="runnable-fixed-x-example"></a>

## 可运行的 fixed-X 示例

完整分析流程及可能得到非空结果的例子，见[中心化配对入门示例](../models/feature-selection/knockoff-fixed-x.md#centered-pair-example)。
下面的选择器示例则预先设定一个必然为空的结果：p=5、q=0.1 时，knockoff+
最小可能计数比为 1/p=0.2>q。因此，无论统计量取何值，即使所有原特征都胜过
其 knockoff，也不会选择任何特征。这是阈值分辨率的限制，不只是某次抽样
不走运或信号较弱。

下面的 QR 设计已中心化，截距投影后仍满足 XᵀX=XkᵀXk=I、XᵀXk=0，
y 服从高斯线性模型。与入门示例相同，该特殊构造要求 n≥2p+1，
不是任意 X 的通用修复。

<!-- api-example: knockoff-selector -->
```python
import numpy as np
from statgpu.feature_selection import FixedXKnockoffSelector

rng = np.random.default_rng(12)
n, p = 120, 5
q = 0.1  # Prespecified: 1/p > q, so knockoff+ must be empty.
Q, _ = np.linalg.qr(np.column_stack([np.ones(n), rng.normal(size=(n, 2*p))]))
X, Xk = Q[:, 1:p+1], Q[:, p+1:2*p+1]
y = 3 * X[:, 0] + rng.normal(size=n)
if not (np.isfinite(q) and 0 < q < 1):
    raise ValueError("q must be finite and strictly between 0 and 1")
selector = FixedXKnockoffSelector(
    q=q, fdr_control="knockoff_plus", backend="numpy", random_state=7,
)
assert selector.fit(X, y, Xk=Xk) is selector
selected = selector.transform(X[:10])
assert selected.shape == (10, int(selector.get_support().sum()))
assert selector.result_.W.shape == (p,)
assert selector.selected_features_.size == 0
assert np.isinf(selector.result_.threshold)
print(selector.selected_features_.tolist())
```

输出为 `[]`，`selected.shape` 为 `(10, 0)`，选择掩码全为 False。
`threshold` 为无穷大，`estimated_fdr=0.0`；后者是空结果的报告约定，
不证明这五个特征都无效。不要在看过数据后只为得到发现而提高 q，也不要添加
无关特征来绕开分辨率限制。应在选择前确定检验的特征集合和可接受的错误率；
若这些要求与 knockoff+ 不匹配，应考虑其他研究设计或方法。
