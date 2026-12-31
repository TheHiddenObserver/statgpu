# 交叉验证

> 语言：中文  
> 最后更新：2026-12-31
> 页面定位：CV 选择与最终重拟合的用户指南  
> 切换：[English](../../en/guides/cross-validation.md)

## 概述

statgpu 中的交叉验证是包在基础估计器外层的**模型选择过程**。典型流程是：

```text
候选参数网格
    -> 在训练折上拟合候选模型
    -> 在验证折上计算分数
    -> 选择候选参数
    -> 在全部观测上重新拟合所选配置
```

本页说明用户需要直接配置、或需要正确理解的公开行为：如何设置数据折和调参网格，求解器与设备如何配合 CV，最终重拟合发生在哪一步，以及 CV 之后的推断应当怎样理解。

如果想进一步理解为什么“选择”和“最终重拟合”要分成两个阶段、沿参数路径复用计算和 GPU 批处理怎样加速、选择缓存能够复用什么，以及这些优化为什么不能改变原来的统计问题，请看 [statgpu 的交叉验证如何工作](cross-validation-design.md)。

## 可用的 CV 估计器

| CV 估计器 | 基础模型 | 主要调参目标 |
|---|---|---|
| `RidgeCV` | `Ridge` | `alpha` |
| `LassoCV` | `Lasso` | `alpha` |
| `ElasticNetCV` | `ElasticNet` | `alpha`，以及可选的 `l1_ratio` |
| `LogisticRegressionCV` | `LogisticRegression` | 正数 `C`（L2 强度倒数） |
| `PenalizedGLM_CV` | 惩罚 GLM / 惩罚 Cox | 给定损失函数与惩罚项下的 `alpha` |
| `CoxPHCV` | `CoxPH` | Cox 惩罚强度 |
| `KernelRidgeCV` | `KernelRidge` | 固定核函数下的 `alpha` |

`KernelRidgeCV` 的 `cv` 只接受整数（不接受自定义 `cv_splits`），并在 `fit` 中支持 `sample_weight`（每折执行加权拟合、加权验证 MSE/R² 与加权最终重拟合，要求每个训练折和验证折总权重均为正）。选择时使用的平均 MSE 与 `best_score_` 报告的平均 R² 不是同一个指标，详见[完整核岭交叉验证参考](../reference/kernel-methods-api.md#kernelridgecv)。协方差选择另见 [GraphicalLassoCV](../models/covariance/covariance-graphical-lasso-cv.md)。

精确的“损失函数 × 惩罚项 × 求解器”支持关系见 [求解器 × 惩罚项兼容性矩阵](solver-penalty-matrix.md)。某个具体模型的统计限制应以对应模型页为准。

## 快速开始

下面每个示例都可独立在 CPU 上运行。回归示例保留最后 20 个观测作为测试集，交叉验证只使用前 80 个观测。标准化、缺失值填补等需要从数据中学习的预处理，也应分别在每个训练折内拟合。

### RidgeCV

<!-- api-example: cv-ridge -->
```python
import numpy as np
from statgpu.linear_model import RidgeCV

rng = np.random.default_rng(17)
X = rng.normal(size=(100, 4))
y = 1.0 + X @ np.array([2.0, -1.0, 0.0, 0.0]) + rng.normal(scale=0.4, size=100)
model = RidgeCV(
    alphas=[0.001, 0.01, 0.1, 1.0], cv=3, random_state=7,
    device="cpu", compute_inference=False,
).fit(X[:80], y[:80])
prediction = model.predict(X[80:])
print(model.alpha_)
print(round(model.score(X[80:], y[80:]), 3))
```

选出的 alpha 为 `0.001`，独立测试集 R² 约为 `0.975`。这些测试数据没有参与交叉验证或最终重拟合。

### LassoCV

`LassoCV` 明确区分交叉验证阶段使用的算法与最终全数据重拟合使用的算法：

<!-- api-example: cv-lasso -->
```python
import numpy as np
from statgpu.linear_model import LassoCV

rng = np.random.default_rng(17)
X = rng.normal(size=(100, 4))
y = 1.0 + X @ np.array([2.0, -1.0, 0.0, 0.0]) + rng.normal(scale=0.4, size=100)
model = LassoCV(
    alphas=[0.001, 0.01, 0.1, 1.0], cv=3, random_state=7,
    device="cpu", compute_inference=False,
    cv_solver="auto", solver="fista",
).fit(X[:80], y[:80])
prediction = model.predict(X[80:])
print(model.alpha_)
print(round(model.score(X[80:], y[80:]), 3))
print(model.cv_solver_)
```

选出的 alpha 为 `0.01`，独立测试集 R² 约为 `0.976`。这个 CPU 示例的选择阶段使用 `coordinate_descent`，最终重拟合使用 `fista`。

`cv_solver_` 记录选择阶段实际执行的算法。旧的 `cpu_solver` 参数已经弃用；迁移方式见 [惩罚模型求解器 API 迁移指南](penalized-solver-api-migration.md)。

### PenalizedGLM_CV

<!-- api-example: cv-poisson -->
```python
import numpy as np
from statgpu.linear_model import PenalizedGLM_CV

rng = np.random.default_rng(17)
X = rng.normal(size=(100, 2))
y = rng.poisson(np.exp(0.3 + X @ np.array([0.5, -0.2])))
model = PenalizedGLM_CV(
    loss="poisson", penalty="l1", alpha_grid=[0.01, 0.05, 0.1],
    cv=3, random_state=7, device="cpu", compute_inference=False,
    max_iter=2000, tol=1e-7,
).fit(X[:80], y[:80])
prediction = model.predict(X[80:])
print(model.alpha_)
print(np.round(prediction[:3], 3))
```

选出的 alpha 为 `0.01`；前三个预测期望计数约为 `[2.108, 1.671, 1.750]`。训练响应是非负整数，但预测均值不必是整数。这个非高斯惩罚模型示例只进行估计，不计算系数推断。

只要对应的损失函数与惩罚项组合支持某个显式求解器，就以用户的显式请求为准；不支持的显式组合会直接报错，而不是静默切换算法。`solver="auto"` 则按照对应模型族公开的自动分发规则选择算法。

## 数据折

`cv` 为整数时，statgpu 会构造 k 折训练/验证划分；如果估计器提供 `random_state`，可以用它让随机划分可复现。

提供 `cv_splits` 参数的估计器还可以直接接收训练索引与验证索引组成的配对：

<!-- api-example: cv-ordered-splits -->
```python
import numpy as np
from sklearn.model_selection import TimeSeriesSplit
from statgpu.linear_model import PenalizedGLM_CV

rng = np.random.default_rng(17)
time = np.linspace(-1.0, 1.0, 90)
X = np.column_stack([time, np.sin(2.0 * np.pi * time)])
y = rng.poisson(np.exp(0.4 + 0.3 * time))
splits = list(TimeSeriesSplit(n_splits=3, gap=2).split(X))
model = PenalizedGLM_CV(
    loss="poisson", penalty="l1", alpha_grid=[0.05, 0.1],
    cv_splits=splits, device="cpu", compute_inference=False,
    max_iter=2000, tol=1e-7,
).fit(X, y)
print(model.alpha_)
```

此例选出 `alpha_=0.05`。每个验证块都位于训练块之后，中间隔开两行。间隔和分组应按实际相关结构选择，示例设置并不保证适用于所有时间序列。最终重拟合仍使用全部 90 行；评估泛化能力时应另外保留未来的测试时段。

当普通随机数据折不符合时间顺序或分组结构时，应提供合适的自定义划分。每对索引都应是一维整数数组，训练集和验证集均非空、互不重叠，且各自没有重复行。校验范围因估计器而异；共享划分器可能转换或展平索引，并跳过空的数据折，因此调用被接受并不证明划分有效。具体划分是否符合科学问题，仍须由用户判断。

**RidgeCV 自定义划分：** 无论是否提供样本权重，各折都严格使用给定的训练行与验证行。训练子集可以留空窗或设置隔离期，验证集也不必覆盖全部观测。索引必须是一维、非空、范围内的整数，每个子集内不得重复，训练与验证之间不得重叠；非法划分会抛出 `ValueError`。

即使不足四行或只有一个 alpha 候选，有效的显式划分也会计算验证评分。构造函数仍要求 `cv>=2`，但实际数据折以显式划分为准，不会被自动生成的折替换。各训练子集和验证子集的权重总量都必须为正，单个观测的权重可以为零。最终重拟合使用传给 `fit` 的全部行。详见 [RidgeCV 划分约定](../reference/linear-model-api.md#custom-ridgecv-training-subsets)。

对于 `PenalizedGLM_CV`，`cv_splits` 可以是列表、元组或生成器等一次性迭代器。重复 `fit()`、scikit-learn 克隆，以及 pickle 序列化后恢复的估计器，都可以复用同一生成器提供的划分。传给估计器后，不要再单独读取该生成器；如果还需要自行检查各折索引，请先转换为列表。

### Cox 数据

Cox 验证评分依赖已观察事件和风险集。使用 `PenalizedGLM_CV(loss="cox_ph", ...)` 时，请把 `y` 组织成 `(n_samples, 2)` 数组，两列依次为 `[time, event]`。每个训练集和验证集都应至少包含一个已观察事件。

训练或验证部分没有事件的数据折会被排除，其余折仍可能完成选择和全数据重拟合。因此，拟合成功并不代表所有请求的数据折都参与了选择；请检查 `cv_results_["fold_valid"]`、`failure_path` 和 `n_effective_folds`。没有可评估折时，拟合会抛出 `RuntimeError`；索引格式错误或训练/验证索引重叠会抛出 `ValueError`。

`PenalizedGLM_CV(loss="cox_ph", ...)` 不支持 `sample_weight`，也不提供选择后的系数推断。`CoxPHCV` 同样会排除缺少事件的数据折，并通过逐候选项的 `effective_fold_counts` 报告实际折数。完整生存数据要求及两种 API 的评分区别见 [Cox 比例风险模型](../models/coxph.md)。

## 调参网格

`RidgeCV`、`LassoCV`、`ElasticNetCV` 和 `KernelRidgeCV` 等专用估计器使用 `alphas`；`PenalizedGLM_CV` 使用 `alpha_grid`。不同目标函数的 alpha 尺度不同：Ridge 使用平均平方损失，而 KernelRidge 使用未归一化的核线性系统。不要未经换算就在两个模型之间照搬网格。

`LogisticRegressionCV` 使用 `Cs`，或通过 `n_Cs` 与 `C_min_ratio` 自动生成网格。正数 `C` 是独立分类器求和尺度的带权 Bernoulli 损失下的 L2 强度倒数，数值越大正则化越弱；选定值记录为 `C_`。直接估计器的特殊无惩罚值 `C=0` 不参与 CV。拟合后应检查实际 `Cs_`，若选定值位于边界，可扩展网格。完整校验与结果说明见[CV API 参考](../reference/linear-model-api.md#logisticregressioncv)。

没有显式提供网格时，估计器会根据数据与模型构造相应的候选网格。用户显式提供的网格通过该估计器的公开输入校验后，即成为本次请求的候选集合。

分位数模型的网格应与所请求的分位数和惩罚项相匹配。拟合后请检查所选 alpha 是否位于网格端点，并按需要扩展搜索范围。分组与自适应惩罚的尺度换算见[进阶：分位数自动网格](#进阶分位数自动网格)；若自适应权重需要通过初始化拟合学习，初始网格只是启发式起点。

沿用 Ridge 快速开始中的 `X, y`，可以改为显式网格：

```python
import numpy as np
from statgpu.linear_model import RidgeCV

model = RidgeCV(
    alphas=np.logspace(-4, 2, 50),
    cv=5, device="cpu", compute_inference=False,
)
model.fit(X[:80], y[:80])
```

对于标量响应的惩罚 CV，通常在正值范围内搜索正则化强度。如果研究目标本身就是无惩罚拟合，应直接使用相应估计器的零惩罚或无惩罚配置，不要假定所有 CV 估计器都会把 0 当作普通候选值。

Cox 调参网格有生存分析专属的验证规则，应查看 Cox 模型页，不要从标量响应 CV 的规则直接推断。

## 样本权重

当某个 CV 估计器支持 `sample_weight` 时，权重会进入训练折的目标函数和相应的加权验证准则，并在选择结束后用于全数据最终重拟合。对于 `PenalizedGLM_CV`，每个实际参与评估的训练折和验证折都必须保留有限且严格为正的分析权重总质量；若某一折的权重总和为 0，则所声明的加权目标本身没有定义，系统会在拟合候选之前报错，而不会把该折静默改成不加权评分。

沿用 Ridge 快速开始的数据，下面演示一组正的训练权重：

```python
import numpy as np
from statgpu.linear_model import RidgeCV

w = np.linspace(0.5, 1.5, 80)
model = RidgeCV(cv=5, device="cpu", compute_inference=False)
model.fit(X[:80], y[:80], sample_weight=w)
```

权重支持并不是“CV”这一名称自动带来的统一能力，而取决于基础损失函数、惩罚项和求解路径。如果显式指定的求解器不支持所请求的带权目标，statgpu 会报错，而不是丢弃权重或静默改成另一个目标函数。具体组合以 [兼容性矩阵](solver-penalty-matrix.md) 和模型页为准。

## 选择与最终重拟合

CV 在各数据折上的拟合只用于评估候选模型。候选网格完成评分后，所选超参数配置会在完整数据上重新拟合一次。

因此：

- `alpha_`（以及适用时的 `l1_ratio_`）属于选择阶段；
- `coef_`、`intercept_`、预测结果与常规已拟合模型诊断属于最终全数据重拟合；
- 当估计器分别提供 CV 求解器和最终重拟合求解器的控制参数时，两个阶段可以合法使用不同算法；
- 支持推断的估计器会在选择完成后，对最终重拟合执行推断，而不是在每个数据折内分别发布推断结果。

为什么这一分离属于 CV 设计本身，而不仅仅是实现细节，见 [statgpu 的交叉验证如何工作](cross-validation-design.md)。

### 逻辑回归分类器的求解器

`LogisticRegressionCV(solver="auto")` 与 `solver="irls"` 对候选拟合和最终重拟合均使用 IRLS；`solver="lbfgs"` 对两个阶段均使用 L-BFGS。CPU 候选项依次拟合。在 CuPy/Torch CUDA 上，`auto`/`irls` 使用批处理 IRLS，L-BFGS 则在所选后端依次拟合候选项。精度设置及其影响的拟合路径见 [Logistic 的后端与交叉验证说明](../models/regression/logistic-regression.md#后端与交叉验证行为)。两种求解器均保留相同的求和损失与 C 倒数尺度的 L2 目标，包括样本权重和不受惩罚的截距。

选择依据是平均验证对数损失最小，而非准确率最高。`mean_loss_` 保存候选项均值，`cv_results_["loss_path"]` 保存逐候选项、逐折损失，`best_score_` 为所选均值的负数。拟合后的 `solver_` 记录实际算法，`estimator_.converged_` 表示最终重拟合是否收敛。IRLS 与 L-BFGS 对 `tol` 的解释不同，详见[模型的停止准则与可运行示例](../models/regression/logistic-regression.md#求解器选择与收敛)。最终推断以选定的 `C_` 为条件，不修正收缩偏差或选参不确定性。

### 选择失败

分位数模型使用 `cv_strategy="strict"` 时，只有每个实际评估的数据折都返回有限验证得分，某个 alpha 才能参与选择。若一折拟合失败且没有有限得分，该 alpha 就会被排除，不能仅用其余成功数据折的平均分继续选择。自动求解的标量或分组 SCAD/MCP 分位数模型在所请求 alpha 上未收敛，也会被视为该折拟合失败。普通求解器仅发出 `ConvergenceWarning`、但仍返回有限结果时，不会单凭警告排除候选项。

使用 `cv_strategy="two_stage"` 时，初步筛选可以保留评分不完整的候选项，但严格细化阶段仍要求每个实际评估的数据折都返回有限得分。Cox 模型按事件情况排除数据折的规则另见 [Cox 数据](#cox-数据)。

## CV 后推断

对于支持 `compute_inference=True` 的估计器，候选模型的拟合只用于选择。statgpu 会先选择调参值，再在全部观测上拟合所选模型，最后才执行请求的推断。

因此，得到的区间和 p 值是**以已经选定的调参配置为条件**的推断，并不会自动修正“调参值由 CV 选择”所引入的额外不确定性。`PenalizedGLM_CV` 会通过推断元数据说明这一点。

统计解释与支持的方法见 [推断模式](inference-modes.md) 和 [惩罚 GLM 推断](penalized-glm-inference.md)。

## 设备行为

CV 与直接估计器采用相同的显式设备规则：

- `device="cpu"` 请求 NumPy CPU 计算；
- `device="cuda"` 请求 CuPy CUDA，不可用时直接报错；
- `device="torch"` 请求 Torch CUDA，不可用时直接报错；
- `device="auto"` 可以根据估计器、工作量和可用后端自动选择。

自动选择可能因估计器、输入与可用后端而变化。如果需要固定执行后端，请显式指定 `device`，并检查该模型的设备限制。

公开设计页进一步解释了为什么自动后端选择和 GPU 批处理可以变化，却不能改变 CV 的统计问题：[statgpu 的交叉验证如何工作](cross-validation-design.md)。完整设备语义见 [设备与 GPU 内存](device-and-memory.md)。

## 拟合结果

不同 CV 估计器公开的详细结果结构并不完全相同，但都会通过相应属性暴露所选调参值以及最终拟合结果。常见属性包括：

| 属性 | 含义 |
|---|---|
| `alpha_` | 选定的正则化强度 |
| `C_` | `LogisticRegressionCV` 选定的 L2 强度倒数 |
| `l1_ratio_` | 搜索 ElasticNet 混合比例时选定的值 |
| `cv_results_` | 该估计器公开的候选项/数据折评分信息 |
| `estimator_` | 适用时，在全数据上重新拟合的最终估计器 |
| `coef_`, `intercept_` | 最终重拟合的参数 |
| `cv_solver_` | `LassoCV` 实际执行的 CV 阶段求解算法 |
| `solver_` | `LogisticRegressionCV` 候选拟合与最终重拟合实际使用的求解器 |

不要假定所有 CV 类的 `cv_results_` 都具有完全相同的数据结构；如果程序依赖某个具体诊断字段，应查看相应估计器或模型的参考文档。

## 如何选择 CV 配置

一个更稳妥的顺序是：

1. 先确定统计模型和惩罚项；
2. 选择符合数据生成结构的数据折；
3. 没有特别理由时，优先使用估计器自动生成的调参网格；
4. 除非需要固定硬件、算法或可复现的执行路径，否则可以保留求解器和设备的自动选择；
5. 除非某种方法明确说明已经校正调参选择带来的不确定性，否则应把 CV 后推断理解为对所选配置条件下的推断。

## 进阶：分位数自动网格

对于 `PenalizedGLM_CV` 的分位数回归路径，自动网格要先确定一个与问题尺度匹配的 `alpha` 起点。它不会用平方残差近似，而是在调用者要求的分位数上、以“仅含截距”的基准模型计算 check 损失（pinball 损失）的次梯度；传入分析权重 `sample_weight` 时，同一个归一化加权次梯度会一致地用于这一步。

分组 SCAD/MCP 的起点会进一步换算到公开的分组惩罚 `alpha` 尺度：先由 `max_g ||score_g||_2 / sqrt(p_g)` 得到特征分数，再与惩罚项的组阈值 `alpha * sqrt(p_g)` 对齐。若 Adaptive L1 的权重是用户给定的固定正值，则先按各坐标的有效自适应权重对次梯度做逐坐标除法，再取最大值；固定正权重的 Adaptive Group Lasso 同理，使用 `max_g ||score_g||_2 / (w_g sqrt(p_g))`。当自适应权重尚未固定、需要由初始化拟合产生时，自动网格仍只是初始化前的启发式起点，并不代表精确的全零 KKT 阈值。

## 相关文档

- [statgpu 的交叉验证如何工作](cross-validation-design.md) — 公开执行模型、加速思想与统计不变量
- [已实现方法](implemented-methods.md) — 可用的公开估计器
- [求解器 × 惩罚项兼容性矩阵](solver-penalty-matrix.md) — 显式组合的兼容性
- [求解器算法](solver-algorithms.md) — 优化算法
- [设备与 GPU 内存](device-and-memory.md) — 后端与设备语义
- [推断模式](inference-modes.md) — 如何选择推断方法
- [惩罚 GLM 推断](penalized-glm-inference.md) — 惩罚拟合/调参后的推断
- [Cox 比例风险模型](../models/coxph.md) — 生存分析专属的 CV 行为
