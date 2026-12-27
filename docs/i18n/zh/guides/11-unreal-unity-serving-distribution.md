# 11 — Unreal Engine 5 与 Unity：推理服务与模型分发

:::tldr
- **目标** | 在 Python（`synop-rs`）或 Rust 中离线训练策略、分类器与 NPC 模型，导出单一统一的 `[Out, In]` `.safetensors`（v1 + v2 LoRA 热切换）或量化 `.gguf` 产物，并在 **Unreal Engine 5.3+** 与 **Unity 2022.3 LTS / Unity 6** 中以确定性帧预算和零停机回滚能力实时提供推理服务。
- **路径** | 离线导出（`06_train_export_for_unreal_unity.py`）-> 校验跨引擎 `[Out, In]` Schema 与 `FiniteState` 门禁 -> 集成 UE5（`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`）或 Unity（`com.synop.runtime-0.1.0-alpha.1.tgz`）-> 运行 9 个引擎示例 -> 使用 `scripts/package_game_engines.py` 打包发布。
- **保证** | 零引擎内训练框架、零外部 NuGet/C++ 依赖、`-fno-exceptions -fno-rtti` UE5 C++20、0B-GC Unity `Span<T>` / `NativeArray<T>` 热循环、IL2CPP AOT `__Internal` 静态链接安全，以及遇到 NaN/Inf 或 Schema 不匹配时的 `WeightHotSwapCoordinator` 原子回滚。
:::

> **设计理念**：游戏引擎**无需**内嵌训练框架。将训练、蒸馏与量化留在 Python（`synop-rs`）或 Rust 中离线完成，把紧凑且经过验证的 `.safetensors` 或 `.gguf` 权重包随游戏内容或在线运营（Live-Ops）补丁一同分发，并严格在 60 FPS（16.6 ms）或 120 FPS（8.3 ms）的帧预算内执行确定性推理。

## 1. 端到端离线到引擎推理服务拓扑

单次离线导出即可生成完全一致的权重二进制文件，通过同一个零依赖原生核心 `libsynop_ffi`，同时由 Unreal Engine 5（`SynopModelDistribution.h`）与 Unity（`SynopModelDistribution.cs`）直接消费。

```mermaid
flowchart TD
    subgraph S1["阶段 1：离线训练与导出（Python / Rust）"]
        TRAIN["训练 / 蒸馏 / 量化<br/>Python (synop-rs) 或 Rust<br/>06_train_export_for_unreal_unity.py"]:::copper
        EXP["统一单产物导出<br/>.safetensors [Out, In] (v1 + v2 LoRA)<br/>或量化 .gguf v3"]
        TRAIN --> EXP
    end

    subgraph S2["阶段 2：内容分发与清单门禁"]
        UE_PKG["Unreal Engine 5.3+<br/>Content/Models/ (UFS Pak 或 NonUFS)<br/>SynOP-UE5-Plugin-v0.1.0-alpha.1.zip"]
        UNI_PKG["Unity 2022.3 LTS / Unity 6<br/>TextAsset (.bytes) / StreamingAssets / Addressables<br/>com.synop.runtime-0.1.0-alpha.1.tgz"]
        VAL["清单 + 形状 + FiniteState 门禁<br/>拒绝缺失键、形状漂移与 NaN/Inf"]:::safe
        EXP --> UE_PKG --> VAL
        EXP --> UNI_PKG --> VAL
    end

    subgraph S3["阶段 3：引擎内实时推理服务"]
        POL["策略帧步进 (0B 帧分配)<br/>USynopModelServingComponent / SynopModelServingBehaviour"]
        NPC["NPC 对话 (分帧切片)<br/>PrefixRadixCache + Multi-LoRA + GrammarBitmaskFsm"]
        MEDIA["视觉与音频推理服务<br/>BGRA8 / Texture2D NCHW · AudioClip / Submix PCM"]
        SWAP["零停机热切换与回滚<br/>WeightHotSwapCoordinator (push / commit / rollback)"]:::safe
        VAL --> POL
        VAL --> NPC
        VAL --> MEDIA
        VAL --> SWAP
    end
```

:::cards
@card [SINGLE ARTIFACT] 跨引擎一致的 `[Out, In]` 契约
`FSynopLinearPolicyModel`（UE5 C++20）与 `SynopLinearPolicyModel`（Unity C#）均采用 PyTorch `nn.Linear` / Rust `[Out, In]` 权重排布（`x @ W^T + b`）。在 Python 或 Rust 中导出一次，即可将完全相同的 `.safetensors` 文件直接放入 UE5 与 Unity，零转置开销。

@card [FRAME-SAFE] 零异常 UE5 与零 GC Unity 热循环
UE5 头文件在完整的 Unreal/Windows 宏隔离下以 `-fno-exceptions -fno-rtti` 编译（`THIRD_PARTY_INCLUDES_START` + 15 项 `#pragma push_macro` 守卫）。Unity 热循环采用 `readonly struct SynopResult<T>`、`Span<float>` 与 `NativeArray<float>`，实现每帧 0B 堆分配。

@card [ATOMIC CUTOVER] `WeightHotSwapCoordinator` + `FiniteState` 门禁
候选 `.safetensors` 或 LoRA 补丁在触碰活跃槽位前会先完成解析、Schema 校验与 IEEE-754 有限性验证（`SYNOP_ERR_NON_FINITE`）。在调用 `CommitHotSwap()` / `CommitActiveModel()` 前始终保留旧版权重，支持单次调用即时回滚。
:::

---

## 2. 跨引擎 `[Out, In]` 张量 Schema 与校验契约

UE5（`FSynopArtifactManifest` + `FSynopLinearPolicyModel`）与 Unity（`SynopArtifactManifest.ForLinearPolicy` + `SynopLinearPolicyModel`）强制执行完全一致的 `.safetensors` v1 键名与形状契约：

| 张量键 | 统一形状（`[Out, In]`） | DType | 必需 | 数学语义 |
| :--- | :--- | :---: | :---: | :--- |
| `w1` | `[HiddenDim, ObsDim]` | `F32` / `BF16` | **是** | 隐藏层投影 $h = \sigma(x_{\text{norm}} W_1^\top + b_1)$ |
| `b1` | `[HiddenDim]`（或 `[1, HiddenDim]`） | `F32` / `BF16` | **是** | 隐藏层偏置 |
| `w2` | `[ActionDim, HiddenDim]` | `F32` / `BF16` | **是** | 输出头 $y_{\text{base}} = h W_2^\top + b_2$ |
| `b2` | `[ActionDim]`（或 `[1, ActionDim]`） | `F32` / `BF16` | **是** | 输出头偏置 |
| `obs_mean` | `[ObsDim]` | `F32` | 可选 | 输入观测均值 $\mu$（必须与 `obs_inv_std` 成对出现） |
| `obs_inv_std` | `[ObsDim]` | `F32` | 可选 | 输入标准差倒数 $\sigma^{-1}$：$x_{\text{norm}} = (x - \mu) \odot \sigma^{-1}$ |
| `lora_a` | `[LoraRank, HiddenDim]`（或 `[LoraRank, ObsDim]`） | `F32` / `BF16` | 可选 | 低秩适配器降维投影 $A$（与 `lora_b` 成对出现） |
| `lora_b` | `[ActionDim, LoraRank]` | `F32` / `BF16` | 可选 | 低秩适配器升维投影 $B$：$y = y_{\text{base}} + \alpha (h A^\top) B^\top$ |
| `lora_scale` | `[1]` | `F32` | 可选 | 标量适配器强度 $\alpha$（省略时默认为 `1.0`） |

请在 `"__metadata__"` 下写入轻量字符串元数据（`model_id`、`version`、`activation`、`lora_scale`、`obs_dim`、`hidden_dim`、`action_dim`），以便游戏客户端在暂存热切换前检查产物兼容性。

### 三阶段分发校验门禁

在将任意磁盘文件、Pak、`TextAsset` 或远程 `Addressables` 载荷提升至活跃服务槽位前，两大引擎均会自动执行三项检查：
1. **Schema 与形状校验**：确认必需键（`w1`、`b1`、`w2`、`b2`）存在、矩阵 `[Out, In]` 维度匹配（`w1.shape == [HiddenDim, ObsDim]`、`w2.shape == [ActionDim, HiddenDim]`）、`obs_mean`/`obs_inv_std` 成对完整，以及 `lora_a`/`lora_b` 成对完整且秩对齐。
2. **`FiniteState` 数值证明**：通过 `synop::Tensor::assert_finite`（UE5）或 `Tensor.AssertFinite()`（Unity）验证每个张量均不含任何 `NaN` 或 `+/-Inf`。损坏的下载文件或数值失稳的导出产物会以 `SYNOP_ERR_NON_FINITE` 干净失败。
3. **切换前不可变暂存**：先完整构建并校验候选模型，再触碰活跃服务权重或递增 `WeightHotSwapCoordinator` 代次。

---

## 3. 完整集成手册：Python 导出 -> UE5 -> Unity

选择下方标签页，查看 Python 离线导出、Unreal Engine 5.3+ 以及 Unity 2022.3 LTS / Unity 6 的可运行命令、完整集成代码及全部内置示例。

:::tabs group=engine
@tab [python] Python（离线训练与导出）
**可运行脚本**：[`examples/python/06_train_export_for_unreal_unity.py`](https://github.com/synop-rs/SynOP/blob/main/examples/python/06_train_export_for_unreal_unity.py) — 在零依赖 Python（`synop-rs`，零 NumPy / 零 PyTorch，基于 Rust `Tape` 自动微分 + `optim.AdamW` + `synop.analysis_engine(non_finite="reject")`）中离线训练真实的两层 MLP 转向策略与 4×4 RGB 视觉分类器，验证全部张量有限性，并将 5 份可直接用于推理服务的产物导出至 `--out-dir`（默认 `target/game-engine-models`）：
- **`npc_policy_v1.safetensors`**：基座两层转向 MLP（`w1: [16, 8]`、`w2: [4, 16]`）+ `obs_mean` / `obs_inv_std`
- **`npc_policy_v2_patch.safetensors`**：微调后的 v2 权重 + 输出层 LoRA（`lora_a: [4, 16]`、`lora_b: [4, 4]`、`lora_scale: [1] = 0.5`），用于实时热切换
- **`npc_policy_v1.gguf`**：经由 `synop.io.GgufWriter` 导出的带 `synop.*` 元数据的 GGUF v3 稠密 F32 归档（`w1`、`b1`、`w2`、`b2`）
- **`vision_classifier_v1.safetensors`**：3 分类 4×4 RGB NCHW 分类器（`obs_dim=48`、`hidden_dim=16`、`action_dim=3`），供 UE5 `USynopCameraVisionComponent` 与 Unity `SynopTextureClassifier` 使用
- **`reference_eval.json`**：确定性参考观测、logits 与 argmax，用于 Python ↔ UE5 C++20 ↔ Unity C# 比特级对等校验

```bash
# Run offline training + unified export for BOTH Unreal Engine 5 and Unity (0 NumPy / 0 PyTorch)
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py \
  --out-dir target/game-engine-models
```

### 导出统一 `.safetensors`（v1 基座 + v2 LoRA 热切换）与 `.gguf`

```python
import synop
from synop import compute, io

# Unified [Out, In] layout — drops identically into BOTH UE5 and Unity (zero transposition).
obs_dim, hidden_dim, action_dim, lora_rank = 8, 32, 4, 4

def export_policy_safetensors(path: str, version: str, lora_scale: float = 0.0) -> None:
    tensors = {
        "w1": synop.Tensor.from_list([0.02] * (hidden_dim * obs_dim), [hidden_dim, obs_dim]),
        "b1": synop.Tensor.from_list([0.0] * hidden_dim, [hidden_dim]),
        "w2": synop.Tensor.from_list([0.02] * (action_dim * hidden_dim), [action_dim, hidden_dim]),
        "b2": synop.Tensor.from_list([0.0] * action_dim, [action_dim]),
        "obs_mean": synop.Tensor.from_list([0.0] * obs_dim, [obs_dim]),
        "obs_inv_std": synop.Tensor.from_list([1.0] * obs_dim, [obs_dim]),
    }
    if lora_scale > 0.0:
        tensors["lora_a"] = synop.Tensor.from_list([0.01] * (lora_rank * hidden_dim), [lora_rank, hidden_dim])
        tensors["lora_b"] = synop.Tensor.from_list([0.05] * (action_dim * lora_rank), [action_dim, lora_rank])
        tensors["lora_scale"] = synop.Tensor.from_list([lora_scale], [1])

    # Hard finite gate: reject NaN/Inf before shipping to UE5 or Unity clients.
    for name, tensor in tensors.items():
        compute.assert_finite(tensor, name)

    metadata = {
        "model_id": "npc_locomotion_policy",
        "version": version,
        "activation": "relu",
        "lora_scale": str(lora_scale),
        "obs_dim": str(obs_dim),
        "hidden_dim": str(hidden_dim),
        "action_dim": str(action_dim),
    }
    io.save_safetensors(path, tensors, metadata)

# 1. Ship v1 base artifact + v2 LoRA hot-swap patch (identical file for UE5 Content/Models & Unity .bytes)
export_policy_safetensors("dist/npc_policy_v1.safetensors", version="1.0.0", lora_scale=0.0)
export_policy_safetensors("dist/npc_policy_v2_lora.safetensors", version="2.0.0", lora_scale=0.75)

# 2. Export compact GGUF v3 projection head (in_features multiple of 256 for Q4_K / 32 for Q8_0)
writer = io.GgufWriter()
writer.add_meta_str("general.architecture", "synop-npc-head")
writer.add_meta_str("general.name", "npc-intent-classifier")
writer.add_meta_u32("synop.in_features", 256)
writer.add_meta_u32("synop.out_features", 4)
writer.add_meta_bool("synop.finite_verified", True)

head_w = synop.Tensor.from_list([0.01] * (4 * 256), [4, 256])
head_b = synop.Tensor.from_list([0.1, -0.1, 0.2, 0.0], [4])
compute.assert_finite(head_w, "head.proj.weight")
compute.assert_finite(head_b, "head.proj.bias")
writer.add_dense_tensor("head.proj.weight", head_w)
writer.add_dense_tensor("head.proj.bias", head_b)
writer.save("dist/npc_head_v1.gguf")
```

### 直接从纯 Rust 导出（`synop-io` + `synop-compute`）

```rust
use std::fs;
use synop_compute::{ComputeContext, DenseTensor, Finite, TypedTensor};
use synop_io::serialize_safetensors_with_metadata;

pub fn export_policy_safetensors(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let ctx = ComputeContext::cpu(4)?;
    let w1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[32, 8], &vec![0.02; 32 * 8])?;
    let b1 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[32], &vec![0.0; 32])?;
    let w2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4, 32], &vec![0.02; 4 * 32])?;
    let b2 = TypedTensor::<Finite>::from_f32_slice(&ctx, &[4], &vec![0.0; 4])?;

    let entries: Vec<(&str, &DenseTensor)> = vec![
        ("w1", w1.as_dense()), ("b1", b1.as_dense()),
        ("w2", w2.as_dense()), ("b2", b2.as_dense()),
    ];
    let meta = [("model_id", "npc_locomotion_policy"), ("version", "1.0.0"), ("activation", "relu")];
    let bytes = serialize_safetensors_with_metadata(&entries, &meta, &ctx)?;
    fs::write(path, bytes)?;
    Ok(())
}
```

@tab [ue5] Unreal Engine 5.3+
**发行归档**：`SynOP-UE5-Plugin-v0.1.0-alpha.1.zip`（通过 `scripts/package_game_engines.py` 构建 — 自包含 `SynOP/` 插件，内置 `cpp/include/synop/`、`generated/include/synop_abi.h`、`unreal/README.md`、`LICENSE` 与对应平台的 `libsynop_ffi`）。
**插件指南**：[`unreal/README.md`](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · **示例目录**：[`examples/unreal/`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/README.md)

### 核心 UE5 推理服务与分发头文件（`Source/SynOPRuntime/Public/`）

| 头文件 | 核心类型 | 职责 |
| :--- | :--- | :--- |
| `SynopModelDistribution.h` | `FSynopTensorSpec`、`FSynopArtifactManifest`、`FSynopTrainedArtifactStore`、`FSynopLinearPolicyModel` | 从磁盘或 Pak `TArrayView<const uint8>` 加载 `.safetensors` / `.gguf`，强制校验 `[Out, In]` 形状与 `FiniteState`（拒绝 `NaN`/`Inf`），执行 `InferLogits` / `InferProbabilities`，并通过 `WeightHotSwapCoordinator` 协调热切换与回滚。 |
| `SynopServingRuntime.h` | `FSynopNpcDialogueSession`、`FSynopPipelineServeBridge` | 纯 C++20（`-fno-exceptions -fno-rtti`）NPC 流式对话（`PrefixRadixCache`、`PagedKvPool`、`MultiLoraBatchDispatcher`、`GrammarBitmaskFsm`、`StatelessTokenSampler`、`StopCriteriaEvaluator`、`ByteVocabDetokenizer`）与具名多范式路由（`Autoregressive`、`Encoder`、`RealtimeControl`、`WorldRollout`）。 |
| `SynopModelServingComponent.h` | `USynopModelServingComponent` | 蓝图可生成的 `UCLASS()` 组件，暴露 `ModelAssetPath`、`ObsDim`、`ActionDim`、`LoadModelFromMemory`、`HotSwapModelFromMemory`、`RollbackLastModel`、`InferAction`、`InferActionProbabilities`，以及安全的 `EndPlay()` 清理（严格保证 `*.generated.h` 位于最后）。 |
| `SynopUnrealMedia.h` 与 `SynopUnrealTypes.h` | `Bgra8PixelsToNchwF32`、`InterleavedPcmToMonoTensorF32`、`FromTArrayViewFinite` | 在 UE5 `TArray<FColor>`（`PF_B8G8R8A8`）、音频 PCM、`TArrayView<const float>` 与 `TypedTensor<FiniteState>` 之间提供零异常桥接。 |

### 开箱即用的 UE5 推理服务、热切换与 NPC 流式对话代码（`-fno-exceptions -fno-rtti`）

```cpp
#include "SynopModelDistribution.h"
#include "SynopServingRuntime.h"
#include "SynopModelServingComponent.h"

// 1. Load v1 policy from cooked Pak memory (FFileHelper::LoadFileToArray -> TArray<uint8>)
const auto Manifest = synop::unreal::FSynopLinearPolicyModel::BuildManifest(
    /*ObsDim=*/8, /*HiddenDim=*/32, /*ActionDim=*/4,
    /*bRequireObsNorm=*/true, /*bRequireLora=*/false, "npc_locomotion_policy", "v1");

synop::unreal::FSynopLinearPolicyModel Policy;
if (Policy.LoadFromMemory(TArrayView<const uint8>(PakBytesV1), &Manifest, "v1").has_value()) {
    TArray<float> ActionProbs;
    if (Policy.InferProbabilities(TArrayView<const float>(SensorObs), ActionProbs).has_value()) {
        // Apply finite action probabilities directly inside TickComponent
    }

    // 2. Zero-downtime v2 LoRA hot-swap: corrupt/NaN payloads fail without touching v1
    if (auto Swap = Policy.HotSwapFromMemory(TArrayView<const uint8>(PatchBytesV2), &Manifest, "v2")) {
        const bool bCanaryHealthy = RunPolicyHealthCheck(Policy);
        if (bCanaryHealthy) {
            (void)Policy.CommitHotSwap();
        } else {
            (void)Policy.Rollback(); // Instant cutover back to retained v1 weights
        }
    }
}

// 3. Frame-budgeted NPC dialogue with shared PrefixRadixCache + GrammarBitmaskFsm
synop::unreal::FSynopNpcDialogueConfig Cfg{};
Cfg.VocabSize = 8u;
Cfg.PageSizeTokens = 4u;
Cfg.PersonaLoraId = 101u;
Cfg.AllowedGrammarTokens = {0u, 1u, 2u, 3u, 4u, 5u}; // Constrain strictly to JSON command tokens
synop::unreal::FSynopNpcDialogueSession Dialogue;
if (Dialogue.Initialize(Cfg).has_value()) {
    (void)Dialogue.PrimeSystemPromptPrefix(WorldLorePrefixTokens);
    // Inside AActor::Tick: stream at most 2 tokens per frame via Dialogue.StepTokens(2u, LogitsProvider)
}
```

### 全部 4 个 Unreal Engine 5 示例（`examples/unreal/`）

| 示例 | 类型 | 演示内容 |
| :--- | :---: | :--- |
| [`SynopPolicyExportAndServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopPolicyExportAndServe.cpp) | **可运行 CMake 端到端** | 离线 `.safetensors` 导出（`obs_mean`/`obs_inv_std` + LoRA）、`FSynopArtifactManifest` 校验、从 `TArray<float>` 执行 `FSynopLinearPolicyModel` 推理、NaN/损坏载荷拒绝、原子 v2 热切换以及即时回滚。 |
| [`SynopQuantizedGgufServe.cpp`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopQuantizedGgufServe.cpp) | **可运行 CMake 端到端** | GGUF v3 导出（`GgufWriter`）、`FSynopTrainedArtifactStore` 加载与清单校验、`F32` / `Q8_0` / `Q4_K` 体积对比检查以及量化线性层推理服务（`fp8_scaled_linear` 与 `gguf_linear`）。 |
| [`SynopNpcDialogueActor.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopNpcDialogueActor.h) | **UE5 `AActor` 即插即用** | 基于 `FSynopNpcDialogueSession`、`PrefixRadixCache`、按 NPC 隔离的 `PersonaLoraId` 与 `GrammarBitmaskFsm` 实现带帧预算控制（`TokensPerTickBudget`）的 NPC 对话与 JSON 指令流式生成。 |
| [`SynopCameraVisionComponent.h`](https://github.com/synop-rs/SynOP/blob/main/examples/unreal/SynopCameraVisionComponent.h) | **UE5 `UActorComponent` 即插即用** | 通过 `Bgra8PixelsToNchwF32` 将 `UTextureRenderTarget2D` `PF_B8G8R8A8`（`TArray<FColor>`）画面转换为已证明有限的 `[1, 3, H, W]` NCHW 张量并执行 `.safetensors` 分类。 |

```bash
# Build and run the standalone C++20 UE5 E2E examples + macro-pollution adapter test via CTest
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build --target \
  synop_ue5_adapter_no_except_test synop_ue5_policy_serve_example synop_ue5_gguf_serve_example
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure
```

@tab [unity] Unity 2022.3 LTS / Unity 6
**发行归档**：`com.synop.runtime-0.1.0-alpha.1.tgz`（通过 `scripts/package_game_engines.py` 构建的标准 UPM tarball，打包 `SynOP.dll`（`netstandard2.1`，零 NuGet 依赖）、`SynOP.Unity.asmdef` 下的 `Runtime/Unity/*.cs`、`Samples~/ServingAndDistribution/`、`unity/README.md` 与 `LICENSE`）。
**UPM 指南**：[`unity/README.md`](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · **示例目录**：[`examples/unity/`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/README.md)

### 核心 Unity 推理服务与分发脚本（`Runtime/Unity/`）

| 脚本 | 核心类型 | 职责 |
| :--- | :--- | :--- |
| `SynopModelDistribution.cs` | `SynopArtifactManifest`、`SynopTrainedArtifactStore`、`SynopLinearPolicyModel` | 从 `TextAsset.bytes`、`StreamingAssets/` 或 `Addressables` 加载 `.safetensors` / `.gguf`，强制校验统一 `[Out, In]` 形状与 IEEE-754 有限性，执行 0B-GC `Span<float>` / `NativeArray<float>` 推理（`InferLogitsInto`、`InferProbabilitiesInto`、`InferArgmax`）并管理热切换与回滚。 |
| `SynopServingRuntime.cs` | `SynopInferenceBudget`、`SynopNpcDialogueSession`、`SynopPipelineServeBridge` | 每帧 token 与毫秒级预算跟踪（`BeginFrame`、`HasBudget`、`TryStepToken`）、流式 NPC 对话（`PrefixRadixCache`、`MultiLoraBatchDispatcher`、`GrammarBitmaskFsm`、`ByteVocabDetokenizer`）以及带确定性 `IDisposable` 释放的多路由服务。 |
| `SynopModelServingBehaviour.cs` | `SynopModelServingBehaviour` | 开箱即用的 `MonoBehaviour`，提供 Inspector 字段（`_modelBytesAsset`、`_streamingAssetsRelativePath`、`_obsDim`、`_actionDim`、`_hiddenActivation`、`_loraScale`）、`LoadFromBytes` / `LoadFromStreamingAssets`、`HotSwapFromBytes`、`RollbackModel`、`CommitActiveModel`，以及 `OnDisable()`/`OnDestroy()` 自动释放。 |
| `MediaInterop.cs` 与 `SynopUnityExtensions.cs` | `Texture2DToNchwF32`、`AudioClipToMonoTensorF32`、`FromNativeArrayFinite` | 使用调用方持有的临时缓冲区实现零 GC 像素、PCM 音频与 `Unity.Collections.NativeArray<T>` 桥接。 |

### 开箱即用的 Unity 推理服务、热切换与 NPC 流式对话代码（兼容 Mono 与 IL2CPP AOT）

```csharp
using System;
using UnityEngine;
using SynOP.Safety;
using SynOP.Serve;
using SynOP.Unity;

public sealed class NpcServingController : MonoBehaviour
{
    [SerializeField] private SynopModelServingBehaviour? _policyServer;
    [SerializeField] private TextAsset? _v1PolicyBytes; // npc_policy_v1.safetensors.bytes
    [SerializeField] private TextAsset? _v2PatchBytes;  // npc_policy_v2_lora.safetensors.bytes

    // Pre-allocated scratch buffers guarantee 0B GC per FixedUpdate frame.
    private readonly float[] _obs = new float[8];
    private readonly float[] _action = new float[4];

    private void Start()
    {
        if (_policyServer != null && _v1PolicyBytes != null)
        {
            _policyServer.Configure(obsDim: 8, actionDim: 4, modelBytesAsset: _v1PolicyBytes, autoLoadOnEnable: false);
            SynopResult<WeightSwapReceipt> res = _policyServer.LoadFromBytes(_v1PolicyBytes.bytes, "v1");
            if (res.IsErr) Debug.LogError("[SynOP] v1 load rejected: " + res.Error.Message);
        }
    }

    private void FixedUpdate()
    {
        if (_policyServer == null || !_policyServer.IsModelLoaded) return;
        FillObservation(_obs);
        // Zero-GC inference directly into caller-owned Span<float> (or NativeArray<float>)
        SynopUnitResult ok = _policyServer.InferActionInto(_obs, _action);
        if (ok.IsOk) ApplyNpcAction(_action);
    }

    public void ApplyDlcHotSwap()
    {
        if (_policyServer == null || _v2PatchBytes == null) return;
        SynopResult<WeightSwapReceipt> swap = _policyServer.HotSwapFromBytes(_v2PatchBytes.bytes, "v2");
        if (swap.IsErr)
        {
            Debug.LogWarning("[SynOP] Patch rejected; v1 remains active: " + swap.Error.Message);
            return;
        }
        // Revert instantly if telemetry degrades, otherwise call _policyServer.CommitActiveModel().
    }

    private void FillObservation(float[] dst) { /* populate sensors */ }
    private void ApplyNpcAction(float[] act) { /* drive locomotion */ }
}
```

### 全部 5 个 Unity 示例（`examples/unity/` 与 UPM `Samples~/ServingAndDistribution/`）

| 脚本 | 使用场景 | 核心 SynOP Unity API |
| :--- | :--- | :--- |
| [`SynopPolicyDistributionExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopPolicyDistributionExample.cs) | 通过 `TextAsset` / `StreamingAssets` / `Addressables` 驱动 50–100 Hz `FixedUpdate` 转向/行为策略，并支持在线 v2 DLC 热切换与即时回滚 | `SynopModelServingBehaviour`、`SynopTrainedArtifactStore`、`WeightSwapReceipt` |
| [`SynopNpcDialogueBehaviour.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopNpcDialogueBehaviour.cs) | 帧预算控制的流式 NPC 对话（`_maxTokensPerFrame`、`_maxMillisecondsPerFrame`），支持按 NPC 切换 LoRA 人设与受约束的游戏指令 token | `SynopNpcDialogueSession`、`SynopInferenceBudget`、`PrefixRadixCache`、`GrammarBitmaskFsm`、`MultiLoraBatchDispatcher` |
| [`SynopTextureClassifier.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopTextureClassifier.cs) | 使用调用方持有临时缓冲区的零 GC `Texture2D` 帧分类，含置信度门控与热切换回滚 | `MediaInterop.Texture2DToNchwF32`、`SynopLinearPolicyModel`、`SynopTrainedArtifactStore` |
| [`SynopAudioCommandTrigger.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopAudioCommandTrigger.cs) | 基于零 GC 单声道 PCM 转换与时域 RMS + 过零率特征的麦克风 / `AudioClip` 语音指令触发器 | `MediaInterop.AudioClipToMonoTensorF32`、`SynopLinearPolicyModel.InferArgmax` |
| [`SynopGgufQuantizedServeExample.cs`](https://github.com/synop-rs/SynOP/blob/main/examples/unity/SynopGgufQuantizedServeExample.cs) | 面向移动端与掌机目标的低显存量化 `.gguf` 权重分发与线性层推理服务（`Q8_0`、`Q4_K`、`FP8 E4M3`） | `GgufFile`、`SynopArtifactManifest.ValidateGguf`、`SynopCompute.GgufLinear`、`SynopCompute.Fp8ScaledLinear` |

- **UPM 安装**：打开 **Window -> Package Manager -> `+` -> Add package from tarball...** 并选择 `com.synop.runtime-0.1.0-alpha.1.tgz`（或通过 **Add package from disk...** 选择 `unity/Packages/com.synop.runtime/package.json`），随后点击 **Samples -> ServingAndDistribution -> Import**。
- **IL2CPP 静态链接**：在 iOS、tvOS、visionOS 与 WebGL 播放器构建（`!UNITY_EDITOR`）下，`SynopNativeLib.LibName` 会自动切换至 `[DllImport("__Internal")]` 以静态链接 `libsynop_ffi.a`。
:::

---

## 4. 分发渠道、帧预算与零停机热切换

### 4.1 平台分发矩阵

| 目标平台 | Unreal Engine 5（`SynopModelDistribution.h`） | Unity（`SynopModelDistribution.cs`） | 推荐格式 |
| :--- | :--- | :--- | :--- |
| **桌面端（Win64 / Linux / macOS）** | `Content/Models/*.safetensors`（`NonUFS` `LoadFromFile` 或 `UFS` Pak `LoadFromMemory`） | `StreamingAssets/SynOP/*.safetensors`（`LoadFromStreamingAssets`）或 `TextAsset` | `.safetensors`（`F32`/`BF16`）或 `.gguf` |
| **主机与打包发行版** | 烘焙后的 `.pak`（`DirectoriesToAlwaysStageAsUFS`）-> `FFileHelper::LoadFileToArray` -> `LoadFromMemory` | `TextAsset`（`.safetensors.bytes`）或 `Addressables` -> `LoadFromBytes` | `.safetensors` + `.gguf` |
| **移动端（iOS / Android）与 WebGL** | 烘焙后的 Pak 内存 + iOS 静态 `libsynop_ffi.a` | `TextAsset.bytes` 或 `Addressables`（避免在 Android APK/WebGL 中调用 `File.ReadAllBytes`）+ `__Internal` 静态链接 | 紧凑 `.safetensors` / `Q4_K` `.gguf` |
| **Live-Ops / DLC 补丁** | 挂载补丁 `.pak` 或经校验的下载缓冲区 -> `HotSwapFromMemory` | `Addressables` 远程目录更新 -> `HotSwapFromBytes` | 小体积 LoRA `.safetensors`（`lora_a`、`lora_b`、`lora_scale`） |

### 4.2 实时推理服务模式与帧预算护栏

1. **帧预算控制下的策略步进（60 FPS = 16.6 ms · 120 FPS = 8.3 ms）**：在 `BeginPlay()` / `Awake()` 中预分配观测与动作临时缓冲区（UE5 中为 `TArray<float>`；Unity 中为 `float[]` 或 `NativeArray<float>`），确保**每帧 0B 堆分配**。面对大规模群体时按帧轮询调度（例如每帧最多更新 `K` 个 NPC），防止 AI 推理突破游戏帧预算。
2. **分帧切片 NPC 对话（`PrefixRadixCache` + Multi-LoRA + 语法 FSM）**：按角色人设一次性缓存共享的世界观系统提示词（`PrimeSystemPromptPrefix` / `CacheSystemPromptPrefix`），无需复制基座权重即可切换角色原型（`PersonaLoraId` / `SwitchPersona`），通过 `GrammarBitmaskFsm` 将 logits 掩蔽至合法 JSON/动作词表，并限制每帧解码步数（UE5 使用 `TokensPerTickBudget`；Unity 使用 `SynopInferenceBudget(maxTokensPerFrame, maxMillisecondsPerFrame)`）。
3. **零 GC 相机与音频感知**：
   - **视觉**：UE5 `Bgra8PixelsToNchwF32`（`PF_B8G8R8A8` `FColor` -> `[1, 3, H, W]`）与 Unity `MediaInterop.Texture2DToNchwF32`（可读 `Texture2D` -> 调用方持有的 `3 * W * H` 临时缓冲区）。
   - **音频**：UE5 `InterleavedPcmToMonoTensorF32`（`ISubmixBufferListener` / `USoundWave`）与 Unity `MediaInterop.AudioClipToMonoTensorF32`（调用方持有的 PCM 临时缓冲区）-> 频谱/时域特征头。
4. **低显存量化 `.gguf` 推理服务**：将稠密投影头打包为 `Q8_0`（块大小 32）、`Q4_K`（超级块大小 256）或逐通道 `FP8 E4M3`，直接经由 `libsynop_ffi` 运行 `synop::compute::gguf_linear` / `SynopCompute.GgufLinear` 或 `fp8_scaled_linear` / `Fp8ScaledLinear`。

### 4.3 零停机热切换与回滚协议

`FSynopTrainedArtifactStore`（UE5）与 `SynopTrainedArtifactStore`（Unity）均将代次跟踪与回滚安全委托给 Rust 的 `WeightHotSwapCoordinator`：

```mermaid
sequenceDiagram
    autonumber
    participant Loader as 补丁 / DLC 加载器
    participant Store as ArtifactStore + 清单
    participant Coord as WeightHotSwapCoordinator
    participant Loop as 帧服务步进

    Loader->>Store: 暂存候选 v2 .safetensors / LoRA 字节（异步）
    Store->>Store: 校验 [Out, In] 形状与 FiniteState（拒绝 NaN/Inf）
    Note over Loader,Store: 若发生 Schema 或 NaN 错误 -> 返回 SYNOP_ERR_NON_FINITE（v1 保持活跃）
    Store->>Coord: push_cutover(candidate_bundle, expected_prev_gen)
    Coord-->>Store: WeightSwapReceipt (active_gen = v2, rollback_retained = 1)
    Loop->>Store: 在 v2 代次上服务下一游戏帧
    Note over Store,Coord: 金丝雀健康 -> commit_cutover(v2) 释放 v1；异常 -> rollback_cutover() 恢复 v1
    Store->>Coord: commit_cutover(v2) 或 rollback_cutover()
```

---

## 5. 打包开箱即用的引擎发行版（`scripts/package_game_engines.py`）

使用零依赖的 Python 3 打包工具 [`scripts/package_game_engines.py`](https://github.com/synop-rs/SynOP/blob/main/scripts/package_game_engines.py) 组装并自检两份发行归档：

:::steps
#### 1. 预检试运行（Dry-Run）
在不写入任何文件的前提下校验插件清单（`SynOP.uplugin`、`package.json`）、头文件清单、`Samples~/ServingAndDistribution/` 以及 Unity `.asmdef` 布局：

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```

#### 2. 构建原生库与托管程序集
编译 release 版 `libsynop_ffi` 与面向 `netstandard2.1` 的 `SynOP.dll`：

```bash
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release
CUDA_VISIBLE_DEVICES= dotnet build csharp/src/SynOP/SynOP.csproj -c Release -f netstandard2.1
```

#### 3. 打包并执行双归档完整性校验
在 `target/release-artifacts/` 下生成 `SynOP-UE5-Plugin-v0.1.0-alpha.1.zip` 与 `com.synop.runtime-0.1.0-alpha.1.tgz`：

```bash
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py \
  --out-dir target/release-artifacts \
  --native-lib Linux=target/release/libsynop_ffi.so \
  --managed-dll csharp/src/SynOP/bin/Release/netstandard2.1/SynOP.dll \
  --verify
```

#### 4. 自动化多平台 GitHub Releases
每次推送 `v*` 标签时，`.github/workflows/release-polyglot.yml` 会为 `linux-x86_64`、`macos-arm64` 与 `windows-x64` 编译 `libsynop_ffi` 以及 `netstandard2.1` 版 `SynOP.dll`，运行 `package_game_engines.py --verify`，并将两份引擎归档附加至 GitHub Release。
:::

---

## 6. 验证边界与如实测试覆盖范围

SynOP 明确区分已在本地通过真实 `libsynop_ffi` 完成验证的范围，与需要已授权 UE5 / Unity Editor 安装环境的引擎编辑器构建范围：

| 验证范围 | 状态 | 证据与精确边界 |
| :--- | :---: | :--- |
| **UE5 C++20 头文件（`-fno-exceptions -fno-rtti`）与真实 FFI** | **已验证** | 通过 CMake/CTest（`synop_ue5_adapter_no_except_test`）在预定义全部 **15 个侵入式 UE5/Windows 宏**（`check`、`verify`、`ensure`、`checkf`、`TEXT`、`PI`、`TRUE`、`FALSE`、`ERROR`、`near`、`far`、`small`、`interface`、`min`、`max`）的条件下编译，并直连 `libsynop_ffi` 实测执行。 |
| **UE5 独立端到端推理服务与 GGUF 示例** | **已验证** | `synop_ue5_policy_serve_example`（`SynopPolicyExportAndServe.cpp`）与 `synop_ue5_gguf_serve_example`（`SynopQuantizedGgufServe.cpp`）经由 `ctest --test-dir cpp/build -R "ue5"` 实测通过，验证 `.safetensors` v1/v2 热切换、NaN 拒绝、回滚以及 `FP8`/`Q8_0`/`Q4_K` 量化线性层对等性。 |
| **Unity `netstandard2.1` 核心 + 适配器真实执行** | **已验证（通过垫片）** | `dotnet test csharp/SynOP.sln -c Release` 在 `UNITY_5_3_OR_NEWER` + `TreatWarningsAsErrors=true` 下结合 Unity API 垫片编译真实的 `unity/Packages/com.synop.runtime/Runtime/Unity/*.cs` 文件，并实测执行直连 `libsynop_ffi.so` 的推理服务、分发、热切换与零 GC `Span<T>` 路径。 |
| **发行归档打包（`.zip` 与 `.tgz`）** | **已验证** | `python3 scripts/package_game_engines.py --verify` 校验自包含 C99/C++20 头文件 + `synop_abi.h`、`SynOP.uplugin` / `package.json` 版本同步、`Samples~/ServingAndDistribution/`、零 `.asmdef` 冲突、`LICENSE` 以及无重复归档条目。 |
| **真实 UE5 Editor / UBT / UHT 与打包发行构建** | **尚未实测** | 需要已授权的 Unreal Engine 5.3+ 安装环境运行 `UnrealBuildTool` / `UnrealHeaderTool`，并在 `Win64`、`Linux`、`Mac`、`Android` 与 `IOS` 上烘焙 `.pak` 包。 |
| **真实 Unity Editor（2022.3 LTS / Unity 6）与真机 IL2CPP 构建** | **尚未实测** | Unity Editor 中的实时 UPM tarball 导入、Inspector 序列化以及 IL2CPP AOT 播放器构建（`iOS`、`Android`、`WebGL`、`Windows`、`macOS`）需要 Unity Editor 安装环境。 |

:::details 完整本地验证命令（CPU 安全，附带 `CUDA_VISIBLE_DEVICES=`）
```bash
# 1. Build native C99 FFI core
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi --release

# 2. Run UE5 C++20 (-fno-exceptions -fno-rtti) macro-pollution + E2E serving/GGUF tests
CUDA_VISIBLE_DEVICES= cmake -S cpp -B cpp/build -DBUILD_TESTING=ON -DSYNOP_FFI_LIB_DIR=$PWD/target/release
CUDA_VISIBLE_DEVICES= cmake --build cpp/build -j
CUDA_VISIBLE_DEVICES= ctest --test-dir cpp/build -R "ue5" --output-on-failure

# 3. Run C# netstandard2.1/net8.0 + Unity adapter live FFI test suite
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln -c Release

# 4. Run Python offline training & unified UE5/Unity export example
CUDA_VISIBLE_DEVICES= .venv/bin/python examples/python/06_train_export_for_unreal_unity.py --out-dir target/game-engine-models

# 5. Pre-flight verify UE5 .zip and Unity UPM .tgz packaging
CUDA_VISIBLE_DEVICES= python3 scripts/package_game_engines.py --dry-run --verify
```
:::

---

## 7. 相关指南与参考资料

- [08 — 多语言原生互操作与游戏 / 移动端引擎](08-polyglot-interop-and-engines.md)
- [04 — 模型与高吞吐推理服务](04-models-and-serving.md)
- [10 — 模型 I/O（GGUF / Safetensors）、HF 加速与基准测试](10-model-io-hf-acceleration-and-benchmarks.md)
- [11 — C# / Unity IL2CPP 互操作架构](../architecture/11-csharp-unity-interop.md)
- [UE5 插件开箱即用 README](https://github.com/synop-rs/SynOP/blob/main/unreal/README.md) · [Unity UPM 开箱即用 README](https://github.com/synop-rs/SynOP/blob/main/unity/README.md) · [SynOP 发布操作手册](https://github.com/synop-rs/SynOP/blob/main/docs/RELEASE.md)
