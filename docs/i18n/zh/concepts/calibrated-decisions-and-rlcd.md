# 校准 System-1 决策与 RLCD（`synop-serve::exec::decision` 与 `synop-framework::rl::calibrated_decision`）

:::tldr
- **解决的问题** | 在分类、路由、安全门控与量表评分任务中，自由格式的自回归思维链会强加多 Token 语言化开销，同时产出的口头置信度未经概率校准。
- **统一设计** | Layer 5（`synop-serve::exec::decision`）负责评估前缀无关的 `CandidateSuffixTrie` 路径、强类型 `DecisionPrimitive`、精确统计校准（`ECE`、`MCE`、`Brier`、`NLL` 与阻尼 Newton-Raphson `TemperatureScaler`）以及 `EscalationPolicy` 门控；Layer 6（`synop-framework::rl::calibrated_decision`）直接结合严格恰当评分规则（`ProperScoringRule`）、平滑列表级间隔损失（`TreeListwiseMarginLoss`）、冻结参考 `KL(p_θ || p_ref)` 锚定与精确字典树边反向传播（`tree_path_calibrated_step`）训练策略。
- **范围与语言对等** | 100% 模型无关（`INV-5`：Layer 5 零训练依赖导入，两层均零模型家族假设），配备 C99 FFI（`synop_c_serve.h`、`synop_c_rl.h`）与 7 种编程语言绑定（**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**）。
:::

---

## 1. System-1 校准决策 vs. 自回归语言化开销

当推理服务运行时需要得出有界判决——如二元通过/拒绝、$K$ 路工具/路由选择或序数量表评分——生成自由格式的自然语言解释会带来三项代价：

1. **串行解码延迟**：自回归生成在输出最终答案 Token 之前，必须串行执行 $O(L_{\text{out}})$ 步受显存带宽限制的前向推理。
2. **解析脆弱性**：下游控制器不得不从无约束文本字符串中提取结构化判决结果。
3. **未校准置信度**：模型自报的置信度文本（例如 `"90% sure"`）与真实序列似然之间耦合微弱，通常无法满足选择性预测（selective prediction）的误差界约束。

SynOP 将快速的 **System-1 校准决策** 与高开销的 **System-2 深度推理** 分离开来：

```mermaid
flowchart LR
    CTX["上下文 Logits / 前缀 KV"]:::copper
    TRIE["CandidateSuffixTrie<br/>前缀无关 Arena 字典树"]:::teal
    PRIM["DecisionPrimitive<br/>Binary · Choice · OrdinalScore"]:::teal
    TEMP["TemperatureScaler<br/>u = ln(T) Newton-Raphson"]:::copper
    GATE["EscalationPolicy<br/>置信度 · 间隔 · 熵"]:::slate
    S1["FastAccept (System-1)<br/>零额外步判决"]:::teal
    S2["EscalateSystem2<br/>完整深度推理 / CoT"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"所有边界均通过"| S1
    GATE -->|"任一边界违背"| S2
```

:::compare
@col a 自回归语言化（始终走 System-2）
- 无论问题难易，每个请求都要串行解码 $L_{\text{out}}$ 个 Token。
- 产出未归一化的自由文本，需要正则表达式或 JSON 后置解析。
- 在没有外部奖励模型的情况下，无法直接优化候选概率校准度。

@col b 非自回归 System-1 + 选择性升级
- **单 Token 候选**：直接基于上下文末尾的 logit 向量，以 **$O(1)$ 零额外解码步** 为全部 $K$ 个候选打分。
- **多 Token 候选**：在前缀无关的 Arena 字典树中，每条公共前缀边仅共享计算一次。
- 将高置信度决策直接路由至 `FastAccept`，把 System-2 算力严格留给 `EscalateSystem2` 场景。
:::

---

## 2. Layer 5 前缀无关 `CandidateSuffixTrie`

`CandidateSuffixTrie`（`crates/synop-serve/src/exec/decision.rs`）将 $K$ 条候选 Token 序列 $\{c_1, \dots, c_K\}$ 编译为紧凑的 Arena 分配字典树（`Vec<TrieNode>`，根节点位于索引 `0`），确保每个候选均终止于互斥的叶节点：

- **严格构建（`from_candidates`）**：拒绝空候选列表、空 Token 序列、重复序列以及严格前缀重叠。
- **EOS 消歧（`from_candidates_with_eos`）**：以 $O(\sum_k |c_k|)$ 复杂度检测任意互为严格前缀的候选，并自动追加 `eos_token_id`，使每个候选占据互不相交的叶节点。
- **零额外步单 Token 快速路径（`is_single_token_all` / `score_single_token_logits`）**：当 `max_depth() == 1` 时，在 `f64` 精度下计算精确的全词表对数似然：
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  随后执行温度缩放的候选概率归一化 $p_k = \operatorname{softmax}_k(\ell_k / T)$。
- **共享前缀多 Token 因子分解（`score_trie_log_probs`）**：**每条字典树边至多查询一次** `node_log_probs(parent_idx, token_id)`（`unique_prefix_paths` / `internal_prefix_nodes` 按广度优先（BFS）顺序枚举最小非根内部前缀），并累加精确的根到叶对数概率之和：
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  每个输出的 `CandidateScoreVector` 均汇报 `probabilities`、`log_probabilities`、`raw_log_likelihoods`、`best_index`、`confidence`（$\max_k p_k$）、`margin`（$p_{(1)} - p_{(2)}$）、香农 `entropy`（$H(p) = -\sum_k p_k \ln p_k$）以及 `normalized_entropy`（$H(p) / \ln K \in [0, 1]$）。

---

## 3. 强类型 `DecisionPrimitive` 与 `DecisionRuntime`

Layer 5 将候选字典树绑定到强类型决策模式（`DecisionPrimitive`），产出结构化的 `DecisionOutput` 变体：

| 原语变体 | 模式输入 | 结构化输出（`DecisionOutput`） | 关键统计量 |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict`（`p_positive >= p_negative`）, `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels`（$K \ge 2$）, `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>`（$K \ge 2$，有限值）, `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std`，以及 `confidence`, `margin`, `entropy` |

对于 `OrdinalScore`，期望值、方差与离散度标准差直接由校准后的分档概率分布计算得出：

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime` 在三个入口函数（`evaluate_single_token`、`evaluate_trie`、`evaluate_log_scores`）背后组合了 `TemperatureScaler`、`EscalationPolicy` 与无锁原子 `DecisionGateTelemetry`（`total_decisions`、`fast_accepted`、`escalated`、`fast_accept_rate`、`escalation_rate`）。

---

## 4. 统计校准与阻尼 Newton-Raphson `TemperatureScaler`

### 精确多类校准指标（`compute_calibration_metrics`）

给定留出集概率向量 $\{p_i\}_{i=1}^N$ 与真实标签 $\{y_i\}_{i=1}^N$，将其划分为 $M$ 个等宽置信度分箱 $B_b = [b/M, (b+1)/M)$（最后一个分箱在 $1.0$ 处为闭区间）：

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### 基于 $u = \ln T$ 的阻尼 Newton-Raphson 温度缩放

`TemperatureScaler::fit_from_logits` 通过优化正温度 $T = e^u$（等价于逆温度 $\beta = e^{-u}$，裁剪至 $u \in [-10, 10]$）来最小化精确的批负对数似然（NLL）：

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

利用关于 $u$ 的解析导数（令 $p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$，随机变量 $Z_i \sim p_i$）：

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

每次迭代中，优化器均启用正定曲率保护（若 $H(u) > 10^{-8}$ 则取 $\kappa = H(u)$，否则取 $\max(F(u), 10^{-6})$），将 Newton 步长裁剪为 $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$，并执行 Armijo 回溯线搜索（$c_1 = 10^{-4}$），直至满足 $|g(u)| \le 10^{-10}$ 或 $|\Delta u| < 10^{-13}$。

---

## 5. 置信度有界 `EscalationPolicy`

`EscalationPolicy::evaluate` 针对校准后的 `DecisionOutput` 检查四项正交的不确定性判据：

| 阈值字段 | 默认值 | 违背变体（`EscalationReason`） | C99 标志位（`synop_c_serve.h`） |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence`（$\max_k p_k < \tau_{\text{conf}}$） | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE`（`1 << 0`） |
| `min_margin` | `0.15` | `NarrowMargin`（$p_{(1)} - p_{(2)} < \tau_{\text{margin}}$） | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN`（`1 << 1`） |
| `max_normalized_entropy` | `0.65` | `HighEntropy`（$H(p)/\ln K > \tau_{H}$） | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY`（`1 << 2`） |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion`（$\sigma_L > \tau_{\sigma}$，仅限序数评分） | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION`（`1 << 3`） |

当零项判据被违背时，门控发出 `EscalationDecision::FastAccept`；否则发出 `EscalationDecision::EscalateSystem2`，并携带全部被违背的原因以供下游路由与遥测使用。

---

## 6. Layer 6 RLCD：恰当评分规则、参考 KL 与字典树反向传播

Layer 6（`crates/synop-framework/src/rl/calibrated_decision.rs`）直接在温度缩放后的候选概率 $p = \operatorname{softmax}(s / \tau)$ 上训练校准决策策略，支持硬标签（`DecisionTarget::Hard(y)`）或单纯形软标签（`DecisionTarget::Soft(q)`，其中 $q \in \Delta^{K-1}$）。

### 严格恰当评分规则（`ProperScoringRule`）

| 变体 | 公式 | 精确梯度性质 |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *（默认）* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | 有界于 $[0, 2]$；精确 Softmax-Jacobian 梯度回传 $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | 尺度归一化余弦评分，具备精确 Softmax-Jacobian 梯度回传 |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | 结合恰当概率校准与平滑列表级分离 |

### 平滑列表级间隔损失（`TreeListwiseMarginLoss`）与冻结参考 KL 锚定

对于 $K \ge 2$ 个候选中的目标类别 $y$，令 $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$，其中 $u_k = s_k / \tau$：

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

对于软标签 $q$，该损失计算 $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$。

当同时提供可选的冻结参考分数 $r$ 与 `kl_coef`（$\beta_{\text{KL}} \ge 0$）时，策略分数与参考分数共享同一温度 $\tau$，从而当 $s = r + c\mathbf{1}$ 时恒有 $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$：

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### 精确字典树边反向传播（`tree_path_calibrated_step`）

对于共享字典树边 $e$（边对数概率为 $z_e$）的多 Token 候选：

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

由于每一项损失分量对常数平移 $s \mapsto s + c\mathbf{1}$ 均保持不变，恒有 $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$，因此被全部 $K$ 个候选共同经过的任意根前缀边都会自动获得精确的 `0.0` 梯度。

### 严格恰当有界 RL 奖励（`rlcd_reward_from_outcome`）

面向同策略 RLVR/RLCD 采样训练器（`GrpoTrainer`、`AgenticGrpoTrainer`），`rlcd_reward_from_outcome(probs, target_class, rule)` 将预测概率映射为 $[0, 1]$ 区间内的有界严格恰当奖励，其在真实分布 $q^*$ 下的期望值在 $p = q^*$ 处取得唯一最大值：

- `LogScore`：$1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore`：$1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore`：$p_y / \|p\|_2$
- `CalibratedHybrid`：各项恰当评分项的凸权重归一化均值（排除间隔项，以保持严格恰当性）。

---

## 7. 端到端流程与 7 语言多语言调用矩阵

```mermaid
sequenceDiagram
    autonumber
    participant Model as 策略 / 推理服务 Logits
    participant L5 as Layer 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Layer 6 RLCD 目标

    Model->>L5: 上下文 logits 或字典树边对数概率
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept 或 EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| 语言 | Layer 5 决策打分与校准 | Layer 5 升级门控 | Layer 6 RLCD 损失与奖励 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | 经 `synop_c_serve.h` 的 P/Invoke（`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`） | 经 `synop_serve_evaluate_escalation_gate` 的 P/Invoke（`SynopServeEscalationResult`） | 经 `synop_c_rl.h` 的 P/Invoke（`SynopRlCalibratedLossResult`） |
| **Java 23 / KMP** | 经 `synop_c_serve.h` 的 Panama FFM `MethodHandle`（已校验 `StructLayout`） | 经 `synop_serve_evaluate_escalation_gate` 的 Panama FFM | 经 `synop_c_rl.h` 的 Panama FFM（`SynopRlCalibratedLossResult`） |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details C99 ABI 定长布局 POD 与规则常量
| 符号 / 常量 | 精确尺寸 / 取值 | 头文件 | 字段 / 语义 |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | 传入 `synop_rl_calibrated_decision_loss` 与 `synop_rl_rlcd_reward` 的 `uint32_t` 规则标签 |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | 写入 `SynopServeEscalationResult.reason_bits` 的位掩码标志 |
:::

---

**相关指南**：[04 — 模型与高吞吐推理服务](../guides/04-models-and-serving.md) · [05 — 通用强化学习与后训练](../guides/05-universal-rl-and-post-training.md) · [08 — 多语言互操作与引擎](../guides/08-polyglot-interop-and-engines.md)
